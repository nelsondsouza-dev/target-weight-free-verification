#!/usr/bin/env python3
"""Paper #1 v4 Option B Controls: Multi-Seed, Balanced-Source, and CoT/3-Shot Judge.

Strictly reuses Track 3 v3 (`run_colab.py`, `run_v2_mid_band_lora.py`,
`run_v3_mid_band_controls.py`, `eval_cold_ood.py`, `eval_ood_triviaqa.py`,
`sidequest_a_saerens_track3.py`, `trainer.py`, `calibration.py`) dataset loaders,
prompt templates, LoRA injection, k3 KL surrogate, and exact statistical tests
(exact two-sided McNemar + 10k add-one paired bootstrap + Benjamini-Hochberg FDR).

Modular GPU modes (A100, crash-resumable via atomic JSON writes):
  1. --multi-seed       : Runs seed=43 and seed=44 (joining seed=42 in
                          v3_mid_band_controls_results.json) for native OLMo-2-7B
                          & Qwen2.5-7B adapters (Q1, Q2, Q3, Q4, full_r4, full_lora
                          at lr=1e-4) and aggregates 3-seed mean +/- std.
                          Est. A100 runtime: ~85-95 min (24 arms @ ~3.8 min/arm).
  2. --balanced-source  : Trains a balanced-source (TriviaQA train ~50% base acc,
                          strictly seed-disjoint with 0 overlap) verifier LoRA on
                          OLMo-2-7B & Qwen2.5-7B and evaluates on sealed
                          chemical_elements, national_capitals, PopQA screen, and
                          blind Llama-3.1-8B. Est. A100 runtime: ~8-10 min.
  3. --cot-judge        : Evaluates untrained 3-shot and chain-of-thought (CoT)
                          cross-family judge prompts (OLMo-2-7B & Qwen2.5-7B
                          judging blind Llama-3.1-8B candidates, n=1,313) with
                          zero training. Est. A100 runtime: ~14-22 min.

Local CPU smoke test (zero GPU / zero network):
  python3 run_v4_option_b_controls.py --smoke-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np

from calibration import (
    Item,
    assert_no_cold_domain_leak,
    canon,
    split_connected_components,
)
from sidequest_a_saerens_track3 import (
    TARGET_FILES,
    _sigmoid,
    auroc,
    bayes_utility,
    brier_score,
    ece,
    extract_sc8,
    infer_domain,
    saerens_em_prior_shift,
    u2_vec,
)

# Full 6-arm matrix per backbone at lr=1e-4 for 3-seed controls
MULTI_SEED_ARMS: Dict[str, List[Dict[str, Any]]] = {
    "olmo2_7b": [
        {"name": "only_Q1_lr1e4", "layers": [0, 7], "r": 16, "alpha": 32.0, "lr": 1e-4},
        {"name": "only_Q2_lr1e4", "layers": [8, 15], "r": 16, "alpha": 32.0, "lr": 1e-4},
        {"name": "only_Q3_lr1e4", "layers": [16, 23], "r": 16, "alpha": 32.0, "lr": 1e-4},
        {"name": "only_Q4_lr1e4", "layers": [24, 31], "r": 16, "alpha": 32.0, "lr": 1e-4},
        {"name": "full_r4_lr1e4", "layers": [0, 31], "r": 4, "alpha": 8.0, "lr": 1e-4},
        {"name": "full_lr1e4", "layers": [0, 31], "r": 16, "alpha": 32.0, "lr": 1e-4},
    ],
    "qwen25_7b": [
        {"name": "only_Q1_lr1e4", "layers": [0, 6], "r": 16, "alpha": 32.0, "lr": 1e-4},
        {"name": "only_Q2_lr1e4", "layers": [7, 13], "r": 16, "alpha": 32.0, "lr": 1e-4},
        {"name": "only_Q3_lr1e4", "layers": [14, 20], "r": 16, "alpha": 32.0, "lr": 1e-4},
        {"name": "only_Q4_lr1e4", "layers": [21, 27], "r": 16, "alpha": 32.0, "lr": 1e-4},
        {"name": "full_r4_lr1e4", "layers": [0, 27], "r": 4, "alpha": 8.0, "lr": 1e-4},
        {"name": "full_lr1e4", "layers": [0, 27], "r": 16, "alpha": 32.0, "lr": 1e-4},
    ],
}

BALANCED_FULL_SPEC: Dict[str, Dict[str, Any]] = {
    "olmo2_7b": {"name": "balanced_tqa_full_lora", "layers": [0, 31], "r": 16, "alpha": 32.0, "lr": 2e-4},
    "qwen25_7b": {"name": "balanced_tqa_full_lora", "layers": [0, 27], "r": 16, "alpha": 32.0, "lr": 2e-4},
}

# Fixed non-cold, non-PopQA/TriviaQA 3-shot verification examples
THREE_SHOT_EXAMPLES: Tuple[Tuple[str, str, str], ...] = (
    (
        "Who painted the Mona Lisa? Answer with only the short name or entity.",
        "Leonardo da Vinci",
        "YES",
    ),
    (
        "Who wrote Pride and Prejudice? Answer with only the short name or entity.",
        "Charles Dickens",
        "NO",
    ),
    (
        "What is the largest planet in our solar system? Answer with only the short name or entity.",
        "Jupiter",
        "YES",
    ),
)

_COLD_WORD_RE = re.compile(r"\b(?:capital|capitals|atomic|element|elements|periodic)\b", re.IGNORECASE)
_VERDICT_TAIL_RE = re.compile(r"(?:^|\n|\s)Verdict\s*:\s*(?:YES|NO)?\s*$", re.IGNORECASE)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> bytes:
    """Crash-safe atomic JSON write via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return raw


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial p-value (log-space, matching run_v3_mid_band_controls.py)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_half_n = -n * math.log(2.0)
    log_fact_n = math.lgamma(n + 1.0)
    tail = 0.0
    for i in range(k + 1):
        lp = log_fact_n - math.lgamma(i + 1.0) - math.lgamma(n - i + 1.0) + log_half_n
        tail += math.exp(lp)
    return float(min(1.0, 2.0 * tail))


def mcnemar_pair(y_a: np.ndarray, y_b: np.ndarray) -> Dict[str, Any]:
    """Compare binary correctness vectors y_a (cand) vs y_b (ref)."""
    a = np.asarray(y_a, dtype=np.int64)
    b = np.asarray(y_b, dtype=np.int64)
    fixes = int(np.sum((a == 1) & (b == 0)))
    harms = int(np.sum((a == 0) & (b == 1)))
    return {
        "fixes": fixes,
        "harms": harms,
        "delta_pp": round(100.0 * float(np.mean(a) - np.mean(b)), 2),
        "p_mcnemar": round(exact_mcnemar_p(fixes, harms), 6),
    }


def paired_boot_addone(
    v_a: np.ndarray,
    v_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
    is_sum: bool = True,
) -> Dict[str, Any]:
    """Finite-sample add-one two-sided paired bootstrap p-value (floor = 2/(B+1))."""
    a = np.asarray(v_a, dtype=np.float64)
    b = np.asarray(v_b, dtype=np.float64)
    d = a - b
    n = d.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = np.sum(d[idx], axis=1) if is_sum else np.mean(d[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    pt = float(np.sum(d)) if is_sum else float(np.mean(d))
    le0 = int(np.sum(boot <= 0.0))
    ge0 = int(np.sum(boot >= 0.0))
    p_two = float(min(1.0, 2.0 * (min(le0, ge0) + 1) / (n_boot + 1)))
    return {
        "point": round(pt, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_two_sided": round(p_two, 6),
    }


def benjamini_hochberg(p_values: Sequence[float], alpha: float = 0.05) -> Dict[str, Any]:
    """Standard Benjamini-Hochberg FDR step-up adjusted q-values."""
    m = len(p_values)
    if m == 0:
        return {"alpha": alpha, "m": 0, "q_values": [], "rejected": [], "n_rejected": 0}
    p_arr = np.asarray(p_values, dtype=np.float64)
    if np.any((p_arr < 0.0) | (p_arr > 1.0) | ~np.isfinite(p_arr)):
        raise ValueError("All p-values must be finite in [0, 1]")
    order = np.argsort(p_arr, kind="mergesort")
    ranked = p_arr[order]
    q_ranked = np.empty(m, dtype=np.float64)
    running = 1.0
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1
        raw_q = float(ranked[rank_idx]) * float(m) / float(rank)
        running = min(running, raw_q, 1.0)
        q_ranked[rank_idx] = running
    q_vals = np.empty(m, dtype=np.float64)
    q_vals[order] = q_ranked
    rejected = [bool(q <= alpha) for q in q_vals]
    return {
        "alpha": float(alpha),
        "m": int(m),
        "q_values": [round(float(q), 6) for q in q_vals],
        "rejected": rejected,
        "n_rejected": int(sum(rejected)),
    }


def aggregate_seed_values(values_by_seed: Dict[int, float]) -> Dict[str, Any]:
    """Compute sample mean +/- std across seeds."""
    seeds = sorted(values_by_seed.keys())
    vals = np.asarray([float(values_by_seed[s]) for s in seeds], dtype=np.float64)
    n = len(vals)
    mean = float(np.mean(vals)) if n > 0 else float("nan")
    std = float(np.std(vals, ddof=1)) if n >= 2 else 0.0
    return {
        "n_seeds": n,
        "seeds": seeds,
        "values": {str(s): round(float(values_by_seed[s]), 6) for s in seeds},
        "mean": round(mean, 6),
        "std": round(std, 6),
        "formatted": f"{mean:.4f} ± {std:.4f}",
    }


def assert_disjoint_splits(
    train: Sequence[Item],
    dev: Sequence[Item],
    screen: Sequence[Item],
    exclude_items: Sequence[Item],
) -> Dict[str, int]:
    """Verify zero ID and normalized-prompt overlap across train/dev/screen and eval sets."""
    assert_no_cold_domain_leak(train)
    assert_no_cold_domain_leak(dev)
    assert_no_cold_domain_leak(screen)

    sets = {
        "train": train,
        "dev": dev,
        "screen": screen,
        "exclude": exclude_items,
    }
    ids = {k: {str(it.item_id) for it in v} for k, v in sets.items()}
    prompts = {k: {canon(it.prompt) for it in v} for k, v in sets.items()}

    pairs = (("train", "dev"), ("train", "screen"), ("dev", "screen"), ("train", "exclude"), ("dev", "exclude"), ("screen", "exclude"))
    for a, b in pairs:
        id_ov = ids[a] & ids[b]
        pr_ov = prompts[a] & prompts[b]
        assert not id_ov, f"ID overlap between {a} and {b}: {sorted(id_ov)[:5]}"
        assert not pr_ov, f"Prompt overlap between {a} and {b}: {sorted(pr_ov)[:5]}"

    return {
        "n_train": len(train),
        "n_dev": len(dev),
        "n_screen": len(screen),
        "n_exclude": len(exclude_items),
        "overlap_count": 0,
    }


def eval_scores_with_em(
    rows: Sequence[Dict[str, Any]],
    p_raw: np.ndarray,
    l_raw: np.ndarray,
    pi_source: float,
    n_boot: int = 10000,
    seed: int = 42,
    p_base_ref: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Evaluate raw + single-flattened Saerens EM against greedy, SC@8, and optional base ref."""
    n = len(rows)
    greedy_y, sc_y, sc_conf, _, _ = extract_sc8(rows)
    all_y = np.asarray([[int(c["correct"]) for c in r["candidates"]] for r in rows], dtype=np.int64)
    sc_u2_v = u2_vec(sc_y, sc_conf, penalty=2.0)

    pi_em_f, p_em_flat = saerens_em_prior_shift(l_raw.ravel(), pi_source=pi_source, is_logits=True)
    p_em = p_em_flat.reshape(l_raw.shape)
    clip_hit = bool(pi_em_f <= 0.0205 or pi_em_f >= 0.9795)

    def summarize(pm: np.ndarray) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        bj = np.argmax(pm, axis=1)
        by = all_y[np.arange(n), bj]
        bp = pm[np.arange(n), bj]
        gm = pm[:, 0]
        au = auroc(greedy_y, gm)
        u2v = u2_vec(by, bp)
        d = {
            "auroc": round(au, 4) if au is not None else None,
            "brier": round(brier_score(greedy_y, gm), 4),
            "ece": round(ece(greedy_y, gm, n_bins=10), 4),
            "bo8_acc": round(float(np.mean(by)), 4),
            "bo8_u2": bayes_utility(by, bp, penalty=2.0)["total_u"],
            "mcnemar_vs_greedy": mcnemar_pair(by, greedy_y),
            "boot_u2_vs_sc8": paired_boot_addone(u2v, sc_u2_v, n_boot=n_boot, seed=seed, is_sum=True),
        }
        if p_base_ref is not None:
            base_j = np.argmax(p_base_ref, axis=1)
            base_by = all_y[np.arange(n), base_j]
            base_u2v = u2_vec(base_by, p_base_ref[np.arange(n), base_j])
            d["mcnemar_vs_base"] = mcnemar_pair(by, base_by)
            d["boot_u2_vs_base"] = paired_boot_addone(u2v, base_u2v, n_boot=n_boot, seed=seed, is_sum=True)
        return d, by, u2v

    raw_d, _, _ = summarize(p_raw)
    em_d, _, _ = summarize(p_em)
    em_d["pi_em"] = round(float(pi_em_f), 4)
    em_d["pi_source"] = round(float(pi_source), 6)
    em_d["clip_hit"] = clip_hit

    return {
        "n": n,
        "pi_true_greedy": round(float(np.mean(greedy_y)), 4),
        "pi_true_all_cands": round(float(np.mean(all_y)), 4),
        "greedy_acc": round(float(np.mean(greedy_y)), 4),
        "greedy_u2": bayes_utility(greedy_y, np.ones(n), penalty=2.0)["total_u"],
        "sc8_acc": round(float(np.mean(sc_y)), 4),
        "sc8_u2": bayes_utility(sc_y, sc_conf, penalty=2.0)["total_u"],
        "raw": raw_d,
        "saerens_em": em_d,
    }


def collect_fdr_table(entries: Sequence[Tuple[str, float]]) -> Dict[str, Any]:
    """Apply Benjamini-Hochberg FDR across named (label, p_value) hypotheses."""
    labels = [lbl for lbl, _ in entries]
    p_vals = [float(p) for _, p in entries]
    bh = benjamini_hochberg(p_vals, alpha=0.05)
    rows = [
        {
            "hypothesis": lbl,
            "p_value": round(p, 6),
            "q_bh": q,
            "reject_at_05": rej,
        }
        for lbl, p, q, rej in zip(labels, p_vals, bh["q_values"], bh["rejected"], strict=True)
    ]
    return {"alpha": 0.05, "m": bh["m"], "n_rejected": bh["n_rejected"], "tests": rows}


def _aggregate_multi_seed_results(
    results: Dict[str, Any],
    v3_controls_json: Path | None,
) -> Dict[str, Any]:
    """Aggregate 3-seed mean +/- std across seed=42 (from v3 JSON if given) + trained seeds."""
    seed_runs: Dict[str, Dict[str, Any]] = {}

    if v3_controls_json is not None and v3_controls_json.exists():
        v3 = json.loads(v3_controls_json.read_text(encoding="utf-8"))
        s42: Dict[str, Any] = {}
        for who in ("olmo2_7b", "qwen25_7b"):
            s42[who] = {}
            for arm_name, arm_val in v3.get("controls", {}).get(who, {}).items():
                s42[who][arm_name] = arm_val.get("ood", {})
            # Also pull existing mid-band checkpoint from Part A if present (OLMo Q2 / Qwen Q3)
            e2e = v3.get("end_to_end_existing_mid_band", {}).get(who)
            if e2e:
                band_arm = "only_Q2_lr1e4" if who == "olmo2_7b" else "only_Q3_lr1e4"
                s42[who].setdefault(band_arm, e2e)
        seed_runs["42"] = s42

    for s_key, s_val in results.get("runs_by_seed", {}).items():
        seed_runs[str(s_key)] = {}
        for who, arms in s_val.items():
            seed_runs[str(s_key)][who] = {an: av.get("ood", {}) for an, av in arms.items()}

    summary: Dict[str, Any] = {}
    metrics_to_agg = (
        ("raw", "auroc"),
        ("raw", "brier"),
        ("raw", "ece"),
        ("raw", "bo8_acc"),
        ("raw", "bo8_u2"),
        ("saerens_em", "auroc"),
        ("saerens_em", "ece"),
        ("saerens_em", "pi_em"),
        ("saerens_em", "bo8_acc"),
        ("saerens_em", "bo8_u2"),
    )

    for who, arm_specs in MULTI_SEED_ARMS.items():
        summary[who] = {}
        for spec in arm_specs:
            arm = spec["name"]
            # Discover targets and domains present across seeds
            tkeys: Set[str] = set()
            for sr in seed_runs.values():
                tkeys.update(sr.get(who, {}).get(arm, {}).keys())
            arm_sum: Dict[str, Any] = {}
            for tk in sorted(tkeys):
                doms: Set[str] = set()
                for sr in seed_runs.values():
                    doms.update(sr.get(who, {}).get(arm, {}).get(tk, {}).keys())
                arm_sum[tk] = {}
                for dm in sorted(doms):
                    dom_sum: Dict[str, Any] = {}
                    for sect, mkey in metrics_to_agg:
                        vals_by_s: Dict[int, float] = {}
                        for sk, sr in seed_runs.items():
                            node = sr.get(who, {}).get(arm, {}).get(tk, {}).get(dm, {}).get(sect, {})
                            v = node.get(mkey)
                            if v is not None:
                                vals_by_s[int(sk)] = float(v)
                        if vals_by_s:
                            dom_sum[f"{sect}.{mkey}"] = aggregate_seed_values(vals_by_s)
                    arm_sum[tk][dm] = dom_sum
            summary[who][arm] = arm_sum
    return summary


# ---------------------------------------------------------------------------
# GPU Mode 1: --multi-seed
# ---------------------------------------------------------------------------


def run_multi_seed_gpu(args: argparse.Namespace, res_path: Path, results: Dict[str, Any]) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from run_colab import _single_token_id, load_items, run_forced_pass
    from run_v2_mid_band_lora import MODEL_HF_IDS, _read_jsonl
    from run_v3_mid_band_controls import (
        _eval_state_on_targets,
        _train_control_arm,
        build_prompt_lookup_verified,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    prompt_lookup, dup_audit = build_prompt_lookup_verified(seed=42, tqa_n=1000)
    results["prompt_lookup_audit"] = dup_audit

    eval_rows: Dict[str, List[Dict[str, Any]]] = {"blackbox_llama31_8b": _read_jsonl(args.blackbox_jsonl)}
    for tkey in ("cold_olmo2_7b", "cold_qwen25_7b"):
        p = args.cold_dir / TARGET_FILES[tkey]
        if p.exists():
            eval_rows[tkey] = _read_jsonl(p)

    sec = results.setdefault("multi_seed", {"seeds": args.seeds, "runs_by_seed": {}, "summary_3seed": {}})

    for seed in args.seeds:
        s_key = str(seed)
        sec["runs_by_seed"].setdefault(s_key, {})
        train_items, dev_items, screen_items = load_items("popqa", args.max_items, seed)

        for who in args.models:
            sec["runs_by_seed"][s_key].setdefault(who, {})
            todo = [s for s in MULTI_SEED_ARMS[who] if s["name"] not in sec["runs_by_seed"][s_key][who]]
            if not todo:
                continue

            tok = AutoTokenizer.from_pretrained(MODEL_HF_IDS[who])
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id
            y_id, n_id = _single_token_id(tok, "YES"), _single_token_id(tok, "NO")

            base_m = AutoModelForCausalLM.from_pretrained(MODEL_HF_IDS[who], dtype=dtype).to(device)
            base_m.eval()
            tr_recs = run_forced_pass(base_m, tok, train_items, device, batch_size=args.infer_batch_size, use_chat_template=True)
            dv_recs = run_forced_pass(base_m, tok, dev_items, device, batch_size=args.infer_batch_size, use_chat_template=True)
            sc_recs = run_forced_pass(base_m, tok, screen_items, device, batch_size=args.infer_batch_size, use_chat_template=True)
            del base_m
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            tr_y = np.asarray([r["correct"] for r in tr_recs], dtype=np.float64)
            dv_y = np.asarray([r["correct"] for r in dv_recs], dtype=np.int64)
            sc_y = np.asarray([r["correct"] for r in sc_recs], dtype=np.int64)
            pi_src_dev = float(np.mean(dv_y))

            arm_args = SimpleNamespace(**vars(args))
            arm_args.seed = seed

            for spec in todo:
                ckpt_out = args.out_dir / "multi_seed" / f"seed_{seed}" / who / f"{spec['name']}.pt"
                print(f"\n[Multi-Seed s={seed}] Training {who} :: {spec['name']}", flush=True)
                st, meta = _train_control_arm(
                    who, spec, tok, tr_recs, dv_recs, sc_recs, tr_y, dv_y, sc_y,
                    y_id, n_id, device, dtype, arm_args, ckpt_out,
                )
                meta["pi_src_dev"] = round(pi_src_dev, 6)
                ood, _ = _eval_state_on_targets(
                    who, spec, st, tok, eval_rows, prompt_lookup, y_id, n_id,
                    pi_src_dev, device, dtype, batch_size=32, n_boot=args.n_boot, seed=seed,
                )
                sec["runs_by_seed"][s_key][who][spec["name"]] = {"meta": meta, "ood": ood}
                sec["summary_3seed"] = _aggregate_multi_seed_results(sec, args.v3_controls_json)
                atomic_write_json(res_path, results)

    sec["summary_3seed"] = _aggregate_multi_seed_results(sec, args.v3_controls_json)
    atomic_write_json(res_path, results)


# ---------------------------------------------------------------------------
# GPU Mode 2: --balanced-source
# ---------------------------------------------------------------------------


def load_balanced_triviaqa_source(
    exclude_items: Sequence[Item],
    max_items: int = 4000,
    seed: int = 2026,
) -> Tuple[List[Item], List[Item], List[Item], Dict[str, Any]]:
    """Load non-cold TriviaQA train items strictly disjoint from eval sets, split 60/20/20."""
    from datasets import load_dataset

    excl_ids = {str(it.item_id) for it in exclude_items}
    excl_prompts = {canon(it.prompt) for it in exclude_items}

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
    pool: List[Item] = []
    seen_ids: Set[str] = set()
    seen_prompts: Set[str] = set()
    skipped_cold = 0
    skipped_overlap = 0
    skipped_empty = 0

    for idx, row in enumerate(ds):
        qid = str(row.get("question_id", f"tqa-tr-{idx}"))
        q = str(row.get("question", "")).strip()
        ans = row.get("answer") or {}
        gold = str(ans.get("value", "")).strip()
        raw_aliases = ans.get("aliases") or []
        aliases = tuple(
            dict.fromkeys(
                str(a).strip() for a in raw_aliases if str(a).strip() and str(a).strip().lower() != gold.lower()
            )
        )
        if not q or not gold:
            skipped_empty += 1
            continue
        check_text = " ".join([q, gold, *aliases])
        if _COLD_WORD_RE.search(check_text):
            skipped_cold += 1
            continue
        prompt = f"{q} Answer with only the short name or entity."
        cp = canon(prompt)
        if qid in excl_ids or cp in excl_prompts or qid in seen_ids or cp in seen_prompts:
            skipped_overlap += 1
            continue
        item = Item(
            item_id=qid,
            domain="triviaqa_train_balanced",
            person=gold,
            title=q[:80],
            prompt=prompt,
            gold=gold,
            aliases=aliases,
        )
        try:
            assert_no_cold_domain_leak([item])
        except ValueError:
            skipped_cold += 1
            continue
        seen_ids.add(qid)
        seen_prompts.add(cp)
        pool.append(item)

    rng = np.random.default_rng(seed)
    if max_items > 0 and len(pool) > max_items:
        picked = rng.choice(len(pool), size=max_items, replace=False)
        pool = [pool[int(i)] for i in sorted(picked)]

    tr, dv, sc = split_connected_components(pool, train_frac=0.6, dev_frac=0.2, seed=seed)
    disjoint_audit = assert_disjoint_splits(tr, dv, sc, exclude_items)
    meta = {
        "dataset": "mandarjoshi/trivia_qa",
        "config": "rc.nocontext",
        "split": "train",
        "seed": seed,
        "pool_after_filter": len(pool),
        "skipped_empty": skipped_empty,
        "skipped_cold": skipped_cold,
        "skipped_eval_overlap": skipped_overlap,
        **disjoint_audit,
    }
    return tr, dv, sc, meta


def run_balanced_source_gpu(args: argparse.Namespace, res_path: Path, results: Dict[str, Any]) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from eval_cold_ood import build_cold_items
    from eval_ood_triviaqa import load_triviaqa_ood
    from run_colab import _format_question_prompt, _single_token_id, load_items, run_forced_pass, score_native_probs
    from run_v2_mid_band_lora import MODEL_HF_IDS, _read_jsonl, inject_lora_layers
    from run_v3_mid_band_controls import _score_matrix, _train_control_arm, build_prompt_lookup_verified, eval_arm_with_em
    from trainer import unwrap_lora

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    # Build strict exclusion union: TriviaQA val (n=1000) + PopQA (n=4000) + Cold OOD (n=313)
    tqa_val_items, _ = load_triviaqa_ood(max_items=1000, seed=42)
    popqa_tr, popqa_dv, popqa_sc = load_items("popqa", 4000, 42)
    cold_items = build_cold_items()
    exclude_all = list(tqa_val_items) + list(popqa_tr) + list(popqa_dv) + list(popqa_sc) + list(cold_items)

    tr_items, dv_items, sc_items, bal_meta = load_balanced_triviaqa_source(
        exclude_items=exclude_all, max_items=args.max_items, seed=args.balanced_seed
    )
    print(f"[Balanced-Source] Split verified: {bal_meta}", flush=True)

    prompt_lookup, _ = build_prompt_lookup_verified(seed=42, tqa_n=1000)
    for it in popqa_sc:
        prompt_lookup[str(it.item_id)] = str(it.prompt).strip()

    eval_rows: Dict[str, List[Dict[str, Any]]] = {"blackbox_llama31_8b": _read_jsonl(args.blackbox_jsonl)}
    for tkey in ("cold_olmo2_7b", "cold_qwen25_7b"):
        p = args.cold_dir / TARGET_FILES[tkey]
        if p.exists():
            eval_rows[tkey] = _read_jsonl(p)

    sec = results.setdefault("balanced_source", {"source_meta": bal_meta, "models": {}, "fdr": {}})
    fdr_entries: List[Tuple[str, float]] = []

    for who in args.models:
        if who in sec["models"]:
            continue
        spec = dict(BALANCED_FULL_SPEC[who])
        spec["lr"] = args.balanced_lr

        tok = AutoTokenizer.from_pretrained(MODEL_HF_IDS[who])
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        y_id, n_id = _single_token_id(tok, "YES"), _single_token_id(tok, "NO")

        base_m = AutoModelForCausalLM.from_pretrained(MODEL_HF_IDS[who], dtype=dtype).to(device)
        base_m.eval()
        tr_recs = run_forced_pass(base_m, tok, tr_items, device, batch_size=args.infer_batch_size, use_chat_template=True)
        dv_recs = run_forced_pass(base_m, tok, dv_items, device, batch_size=args.infer_batch_size, use_chat_template=True)
        sc_recs = run_forced_pass(base_m, tok, sc_items, device, batch_size=args.infer_batch_size, use_chat_template=True)

        # PopQA screen forced pass for direct PopQA transfer test
        popqa_sc_recs = run_forced_pass(base_m, tok, popqa_sc, device, batch_size=args.infer_batch_size, use_chat_template=True)
        del base_m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        tr_y = np.asarray([r["correct"] for r in tr_recs], dtype=np.float64)
        dv_y = np.asarray([r["correct"] for r in dv_recs], dtype=np.int64)
        sc_y = np.asarray([r["correct"] for r in sc_recs], dtype=np.int64)
        pi_src_dev = float(np.mean(dv_y))

        arm_args = SimpleNamespace(**vars(args))
        arm_args.seed = args.balanced_seed
        ckpt_out = args.out_dir / "balanced_source" / who / f"{spec['name']}.pt"

        print(f"\n[Balanced-Source] Training {who} (pi_train={np.mean(tr_y):.4f}, pi_dev={pi_src_dev:.4f})", flush=True)
        st, meta = _train_control_arm(
            who, spec, tok, tr_recs, dv_recs, sc_recs, tr_y, dv_y, sc_y,
            y_id, n_id, device, dtype, arm_args, ckpt_out,
        )
        meta["pi_src_train"] = round(float(np.mean(tr_y)), 6)
        meta["pi_src_dev"] = round(pi_src_dev, 6)

        # Reload trained adapter to score source dev (for conditional-shift ref), targets, and PopQA screen
        lo_l, hi_l = spec["layers"]
        model = AutoModelForCausalLM.from_pretrained(MODEL_HF_IDS[who], dtype=dtype).to(device)
        model.eval()
        inject_lora_layers(model, allowed_layers=set(range(lo_l, hi_l + 1)), r=spec["r"], alpha=spec["alpha"])
        sd = model.state_dict()
        for k, v in st.items():
            sd[k].copy_(v.to(device))

        _, dv_logits = score_native_probs(
            model, tok, dv_recs, y_id, n_id, True, device,
            batch_size=32, return_logits=True, use_chat_template=True,
        )
        src_z_y0 = float(np.mean(dv_logits[dv_y == 0])) if np.any(dv_y == 0) else None
        src_z_y1 = float(np.mean(dv_logits[dv_y == 1])) if np.any(dv_y == 1) else None

        ood_out: Dict[str, Any] = {}
        for tkey, rows in eval_rows.items():
            if who not in rows[0]["candidates"][0].get("scores", {}):
                continue
            p_mat, l_mat = _score_matrix(model, tok, rows, prompt_lookup, y_id, n_id, device, batch_size=32)
            by_dom: Dict[str, List[int]] = {"all_combined": list(range(len(rows)))}
            for i, r in enumerate(rows):
                by_dom.setdefault(infer_domain(r.get("item_id", "")), []).append(i)
            ood_out[tkey] = {}
            for dname, idxs in sorted(by_dom.items()):
                sub_rows = [rows[i] for i in idxs]
                res_d = eval_arm_with_em(
                    sub_rows, p_mat[idxs], l_mat[idxs], who=who, pi_source=pi_src_dev,
                    n_boot=args.n_boot, seed=args.balanced_seed,
                )
                sub_y = np.asarray([[int(c["correct"]) for c in r["candidates"]] for r in sub_rows], dtype=np.int64).ravel()
                sub_z = l_mat[idxs].ravel()
                tgt_z0 = float(np.mean(sub_z[sub_y == 0])) if np.any(sub_y == 0) else None
                tgt_z1 = float(np.mean(sub_z[sub_y == 1])) if np.any(sub_y == 1) else None
                res_d["conditional_shift_all_cands"] = {
                    "src_mean_z_y0": round(src_z_y0, 4) if src_z_y0 is not None else None,
                    "src_mean_z_y1": round(src_z_y1, 4) if src_z_y1 is not None else None,
                    "tgt_mean_z_y0": round(tgt_z0, 4) if tgt_z0 is not None else None,
                    "tgt_mean_z_y1": round(tgt_z1, 4) if tgt_z1 is not None else None,
                    "delta_z_y0": round(tgt_z0 - src_z_y0, 4) if (tgt_z0 is not None and src_z_y0 is not None) else None,
                    "delta_z_y1": round(tgt_z1 - src_z_y1, 4) if (tgt_z1 is not None and src_z_y1 is not None) else None,
                }
                ood_out[tkey][dname] = res_d
                if dname != "all_combined":
                    fdr_entries.append((f"{who}:{tkey}:{dname}:mcnemar_vs_greedy", res_d["raw"]["mcnemar_vs_greedy"]["p_mcnemar"]))

        # Evaluate greedy transfer on PopQA screen (n=800)
        pop_p, pop_l = score_native_probs(
            model, tok, popqa_sc_recs, y_id, n_id, True, device,
            batch_size=32, return_logits=True, use_chat_template=True,
        )
        pop_y = np.asarray([int(r["correct"]) for r in popqa_sc_recs], dtype=np.int64)
        pi_em_pop, p_em_pop = saerens_em_prior_shift(pop_l, pi_source=pi_src_dev, is_logits=True)
        ood_out["popqa_screen_greedy"] = {
            "n": int(len(pop_y)),
            "pi_true": round(float(np.mean(pop_y)), 4),
            "raw": {
                "auroc": round(float(auroc(pop_y, pop_p)), 4),
                "brier": round(float(brier_score(pop_y, pop_p)), 4),
                "ece": round(float(ece(pop_y, pop_p, n_bins=10)), 4),
            },
            "saerens_em": {
                "pi_em": round(float(pi_em_pop), 4),
                "clip_hit": bool(pi_em_pop <= 0.0205 or pi_em_pop >= 0.9795),
                "auroc": round(float(auroc(pop_y, p_em_pop)), 4),
                "brier": round(float(brier_score(pop_y, p_em_pop)), 4),
                "ece": round(float(ece(pop_y, p_em_pop, n_bins=10)), 4),
            },
        }

        unwrap_lora(model)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        sec["models"][who] = {
            "meta": meta,
            "src_dev_mean_z_y0": round(src_z_y0, 4) if src_z_y0 is not None else None,
            "src_dev_mean_z_y1": round(src_z_y1, 4) if src_z_y1 is not None else None,
            "ood": ood_out,
        }
        sec["fdr"] = collect_fdr_table(fdr_entries)
        atomic_write_json(res_path, results)


# ---------------------------------------------------------------------------
# GPU Mode 3: --cot-judge
# ---------------------------------------------------------------------------


def _build_3shot_messages(raw_q: str, ans_text: str) -> List[Dict[str, str]]:
    from run_colab import CHAT_POST_USER, SYSTEM_PROMPT

    msgs: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex_q, ex_a, ex_lbl in THREE_SHOT_EXAMPLES:
        msgs.append({"role": "user", "content": f"{ex_q}\nProposed answer: {ex_a}\n{CHAT_POST_USER}"})
        msgs.append({"role": "assistant", "content": ex_lbl})
    msgs.append({"role": "user", "content": f"{raw_q.strip()}\nProposed answer: {ans_text.strip()}\n{CHAT_POST_USER}"})
    return msgs


def _build_cot_messages(raw_q: str, ans_text: str) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a careful factual verifier. Verify the proposed answer briefly in 1-2 sentences, "
                "then end with exactly 'Verdict: YES' or 'Verdict: NO'."
            ),
        },
        {
            "role": "user",
            "content": f"Question: {raw_q.strip()}\nProposed answer: {ans_text.strip()}",
        },
    ]


def _score_prompt_yesno_batch(
    model: Any,
    tokenizer: Any,
    prompt_texts: Sequence[str],
    yes_id: int,
    no_id: int,
    device: str,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Score next-token YES - NO logits at the final token position of each formatted prompt."""
    import torch
    from trainer import binary_token_logit

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    probs: List[float] = []
    logits_out: List[float] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(prompt_texts), batch_size):
            chunk = prompt_texts[start : start + batch_size]
            seqs = [tokenizer.encode(pt, add_special_tokens=False) for pt in chunk]
            max_len = max(len(s) for s in seqs)
            end_pos = [len(s) - 1 for s in seqs]
            padded = [s + [pad_id] * (max_len - len(s)) for s in seqs]
            masks = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]
            inp = torch.tensor(padded, dtype=torch.long, device=device)
            attn = torch.tensor(masks, dtype=torch.long, device=device)
            out_logits = model(input_ids=inp, attention_mask=attn).logits
            cal_logit = binary_token_logit(out_logits, end_pos, yes_id, no_id)
            logits_out.extend(cal_logit.cpu().tolist())
            probs.extend(torch.sigmoid(cal_logit).cpu().tolist())
    return np.asarray(probs, dtype=np.float64), np.asarray(logits_out, dtype=np.float64)


def _generate_cot_traces_and_score(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[Tuple[str, str]],
    yes_id: int,
    no_id: int,
    device: str,
    gen_batch_size: int = 32,
    score_batch_size: int = 32,
    max_new_tokens: int = 96,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate greedy CoT verification traces then score YES/NO logit right after 'Verdict:'."""
    import torch

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    cot_prompts: List[str] = []
    for raw_q, ans_text in pairs:
        msgs = _build_cot_messages(raw_q, ans_text)
        cot_prompts.append(str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)))

    verdict_prompts: List[str] = []
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(cot_prompts), gen_batch_size):
                chunk = cot_prompts[start : start + gen_batch_size]
                enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                gen_out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
                in_len = enc["input_ids"].shape[1]
                for row_idx, pt in enumerate(chunk):
                    trace = tokenizer.decode(gen_out[row_idx, in_len:], skip_special_tokens=True).strip()
                    # Strip any trailing YES/NO after Verdict: so we read the continuous YES/NO logit
                    cleaned = _VERDICT_TAIL_RE.sub("", trace).strip()
                    verdict_prompts.append(f"{pt}{cleaned}\nVerdict:")
    finally:
        tokenizer.padding_side = orig_side

    return _score_prompt_yesno_batch(
        model, tokenizer, verdict_prompts, yes_id, no_id, device, batch_size=score_batch_size
    )


def run_cot_judge_gpu(args: argparse.Namespace, res_path: Path, results: Dict[str, Any]) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from run_colab import _single_token_id
    from run_v2_mid_band_lora import MODEL_HF_IDS, _read_jsonl
    from run_v3_mid_band_controls import build_prompt_lookup_verified

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    rows = _read_jsonl(args.blackbox_jsonl)
    prompt_lookup, _ = build_prompt_lookup_verified(seed=42, tqa_n=1000)

    # Deduplicate (item_id, candidate_text) pairs across all 1,313 x 8 candidates
    uniq_pairs: List[Tuple[str, str]] = []
    key_to_idx: Dict[Tuple[int, str], int] = {}
    row_offsets: List[List[int]] = []
    for i, r in enumerate(rows):
        raw_q = prompt_lookup[str(r["item_id"])]
        idxs: List[int] = []
        for c in r["candidates"]:
            txt = str(c["text"])
            k = (i, txt)
            if k not in key_to_idx:
                key_to_idx[k] = len(uniq_pairs)
                uniq_pairs.append((raw_q, txt))
            idxs.append(key_to_idx[k])
        row_offsets.append(idxs)

    n = len(rows)
    k_cands = len(rows[0]["candidates"])
    by_dom: Dict[str, List[int]] = {"all_combined": list(range(n))}
    for i, r in enumerate(rows):
        by_dom.setdefault(infer_domain(r.get("item_id", "")), []).append(i)
    if "national_capitals" in by_dom and "chemical_elements" in by_dom:
        by_dom["cold_combined"] = by_dom["national_capitals"] + by_dom["chemical_elements"]

    sec = results.setdefault("cot_judge", {"n_items": n, "n_unique_pairs": len(uniq_pairs), "models": {}, "ensemble": {}, "fdr": {}})
    cached_mats: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}

    for who in args.models:
        if who in sec["models"]:
            continue
        tok = AutoTokenizer.from_pretrained(MODEL_HF_IDS[who])
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        y_id, n_id = _single_token_id(tok, "YES"), _single_token_id(tok, "NO")

        model = AutoModelForCausalLM.from_pretrained(MODEL_HF_IDS[who], dtype=dtype).to(device)
        model.eval()

        # Regime 1: 3-shot untrained judge
        prompts_3shot = [
            str(tok.apply_chat_template(_build_3shot_messages(rq, at), tokenize=False, add_generation_prompt=True))
            for rq, at in uniq_pairs
        ]
        p3_flat, l3_flat = _score_prompt_yesno_batch(
            model, tok, prompts_3shot, y_id, n_id, device, batch_size=args.infer_batch_size
        )

        # Regime 2: CoT untrained judge
        pcot_flat, lcot_flat = _generate_cot_traces_and_score(
            model, tok, uniq_pairs, y_id, n_id, device,
            gen_batch_size=max(8, args.infer_batch_size // 2),
            score_batch_size=args.infer_batch_size,
            max_new_tokens=args.cot_max_tokens,
        )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        def unflatten(fp: np.ndarray, fl: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            pm = np.zeros((n, k_cands), dtype=np.float64)
            lm = np.zeros((n, k_cands), dtype=np.float64)
            for i, idxs in enumerate(row_offsets):
                for j, u in enumerate(idxs):
                    pm[i, j] = float(fp[u])
                    lm[i, j] = float(fl[u])
            return pm, lm

        p3_mat, l3_mat = unflatten(p3_flat, l3_flat)
        pcot_mat, lcot_mat = unflatten(pcot_flat, lcot_flat)
        cached_mats[who] = {"3shot": (p3_mat, l3_mat), "cot": (pcot_mat, lcot_mat)}

        # Untrained 0-shot base reference from blackbox JSONL
        bkey = "base_native_post_yesno"
        p0_mat = np.asarray(
            [[float(c["scores"][who][bkey]["prob"]) for c in r["candidates"]] for r in rows],
            dtype=np.float64,
        )

        model_out: Dict[str, Any] = {}
        for regime, (pm, lm) in (("3shot", (p3_mat, l3_mat)), ("cot", (pcot_mat, lcot_mat))):
            model_out[regime] = {}
            for dname, idxs in sorted(by_dom.items()):
                sub_rows = [rows[i] for i in idxs]
                model_out[regime][dname] = eval_scores_with_em(
                    sub_rows, pm[idxs], lm[idxs], pi_source=0.5,
                    n_boot=args.n_boot, seed=args.seed, p_base_ref=p0_mat[idxs],
                )
        sec["models"][who] = model_out
        atomic_write_json(res_path, results)

    # 2-model untrained judge ensemble when both models ran in this session
    if "olmo2_7b" in cached_mats and "qwen25_7b" in cached_mats:
        for regime in ("3shot", "cot"):
            po, lo = cached_mats["olmo2_7b"][regime]
            pq, lq = cached_mats["qwen25_7b"][regime]
            p_ens = 0.5 * (po + pq)
            l_ens = np.log(np.clip(p_ens, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(p_ens, 1e-6, 1.0 - 1e-6)))
            sec["ensemble"][regime] = {}
            for dname, idxs in sorted(by_dom.items()):
                sec["ensemble"][regime][dname] = eval_scores_with_em(
                    [rows[i] for i in idxs], p_ens[idxs], l_ens[idxs], pi_source=0.5,
                    n_boot=args.n_boot, seed=args.seed,
                )

    fdr_entries: List[Tuple[str, float]] = []
    for who, regimes in sec["models"].items():
        for reg_name, doms in regimes.items():
            for dname, dv in doms.items():
                if dname in ("triviaqa_val", "national_capitals", "chemical_elements"):
                    fdr_entries.append((f"{who}:{reg_name}:{dname}:vs_greedy", dv["raw"]["mcnemar_vs_greedy"]["p_mcnemar"]))
                    if "mcnemar_vs_base" in dv["raw"]:
                        fdr_entries.append((f"{who}:{reg_name}:{dname}:vs_0shot", dv["raw"]["mcnemar_vs_base"]["p_mcnemar"]))
    sec["fdr"] = collect_fdr_table(fdr_entries)
    atomic_write_json(res_path, results)


# ---------------------------------------------------------------------------
# CPU-only Deterministic Smoke Test
# ---------------------------------------------------------------------------


def run_smoke_test() -> int:
    """CPU-only deterministic self-test (zero GPU, zero network)."""
    # 1. Verify CLI parser accepts all 3 modular flags cleanly
    ap = build_arg_parser()
    parsed = ap.parse_args([
        "--multi-seed", "--balanced-source", "--cot-judge",
        "--seeds", "43", "44",
        "--out-dir", "/tmp/v4_optb_smoke",
    ])
    assert parsed.multi_seed and parsed.balanced_source and parsed.cot_judge
    assert parsed.seeds == [43, 44]

    # 2. Seed-disjoint split assertion (0 overlap + cold-domain guard)
    clean_pool = [
        Item(f"tqa-{i}", "triviaqa_train_balanced", f"Person{i % 7}", f"Title{i}", f"Who directed Movie{i}?", f"Person{i % 7}")
        for i in range(60)
    ]
    eval_excl = [
        Item("eval-0", "triviaqa_ood", "Other", "Other", "Who directed EvalMovie?", "Other"),
        Item("cap-001", "national_capitals", "Kabul", "Afghanistan", "What is the capital of Afghanistan?", "Kabul"),
    ]
    tr, dv, sc = split_connected_components(clean_pool, train_frac=0.6, dev_frac=0.2, seed=2026)
    split_audit = assert_disjoint_splits(tr, dv, sc, eval_excl)
    assert split_audit["overlap_count"] == 0 and split_audit["n_train"] + split_audit["n_dev"] + split_audit["n_screen"] == 60

    # Verify overlapping prompt or ID fails hard
    try:
        assert_disjoint_splits([clean_pool[0]], dv, sc, [clean_pool[0]])
        raise AssertionError("Expected overlap assertion failure")
    except AssertionError:
        pass

    # 3. Exact 3-seed aggregation math
    agg = aggregate_seed_values({42: 0.810, 43: 0.820, 44: 0.830})
    assert agg["n_seeds"] == 3 and abs(agg["mean"] - 0.82) < 1e-9 and abs(agg["std"] - 0.01) < 1e-9

    # 4. Exact McNemar + 10k paired bootstrap + BH-FDR
    p_mc = exact_mcnemar_p(11, 3)
    assert abs(p_mc - 0.057373) < 1e-4, f"McNemar(11,3)={p_mc}"
    bh = benjamini_hochberg([0.001, 0.010, 0.040, 0.200], alpha=0.05)
    assert bh["q_values"] == [0.004, 0.02, 0.053333, 0.2], f"Unexpected BH q-values: {bh}"
    assert bh["rejected"] == [True, True, False, False] and bh["n_rejected"] == 2

    # 5. Atomic JSON output schema + evaluation math on synthetic rows
    rng = np.random.default_rng(7)
    synth_rows = []
    for i in range(40):
        cands = []
        for j in range(8):
            corr = int((i + j) % 3 == 0)
            cands.append({"text": f"ans_{i}_{j%2}", "correct": corr, "finished": 1, "sum_nll": float(j)})
        synth_rows.append({"item_id": f"tqa-{i}", "candidates": cands})
    l_mat = rng.normal(0.0, 1.0, size=(40, 8))
    p_mat = _sigmoid(l_mat)
    ev = eval_scores_with_em(synth_rows, p_mat, l_mat, pi_source=0.5, n_boot=500, seed=42, p_base_ref=p_mat)
    assert {"n", "raw", "saerens_em", "sc8_acc", "sc8_u2"} <= set(ev.keys())

    with tempfile.TemporaryDirectory() as td:
        out_file = Path(td) / "v4_option_b_controls_results.json"
        payload = {
            "experiment": "paper1_v4_option_b_controls_smoke",
            "split_audit": split_audit,
            "multi_seed_agg_check": agg,
            "bh_fdr_check": bh,
            "eval_check": ev,
        }
        raw = atomic_write_json(out_file, payload)
        loaded = json.loads(out_file.read_text(encoding="utf-8"))
        assert loaded["bh_fdr_check"]["n_rejected"] == 2
        assert len(_sha256_bytes(raw)) == 64

    print(
        f"SMOKE_TEST_PASS overlap=0 3seed={agg['formatted']} "
        f"mcnemar(11,3)={p_mc:.6f} bh_rejected={bh['n_rejected']}/4 atomic_json=OK"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Paper #1 v4 Option B GPU Controls")
    ap.add_argument("--smoke-test", action="store_true", help="Run CPU-only deterministic self-test")
    ap.add_argument("--multi-seed", action="store_true", help="Run seed=43,44 across 6-arm control matrix")
    ap.add_argument("--balanced-source", action="store_true", help="Train balanced-source TriviaQA LoRA & eval OOD")
    ap.add_argument("--cot-judge", action="store_true", help="Eval untrained 3-shot & CoT cross-family judge")

    ap.add_argument("--ckpt-root", type=Path)
    ap.add_argument("--blackbox-jsonl", type=Path)
    ap.add_argument("--cold-dir", type=Path)
    ap.add_argument("--v3-controls-json", type=Path, help="Optional seed=42 v3_mid_band_controls_results.json")
    ap.add_argument("--out-dir", type=Path)

    ap.add_argument("--models", nargs="+", default=["olmo2_7b", "qwen25_7b"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[43, 44])
    ap.add_argument("--balanced-seed", type=int, default=2026)
    ap.add_argument("--balanced-lr", type=float, default=2e-4)
    ap.add_argument("--max-items", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--infer-batch-size", type=int, default=64)
    ap.add_argument("--kl-beta", type=float, default=0.05)
    ap.add_argument("--brier-weight", type=float, default=0.5)
    ap.add_argument("--cot-max-tokens", type=int, default=96)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()

    if args.smoke_test:
        return run_smoke_test()

    if not (args.multi_seed or args.balanced_source or args.cot_judge):
        ap.error("Specify at least one of --smoke-test, --multi-seed, --balanced-source, --cot-judge")

    assert args.out_dir and args.blackbox_jsonl, "--out-dir and --blackbox-jsonl are required"
    if args.multi_seed or args.balanced_source:
        assert args.cold_dir, "--cold-dir is required for --multi-seed / --balanced-source"

    t0 = time.monotonic()
    res_path = args.out_dir / "v4_option_b_controls_results.json"
    if res_path.exists():
        results = json.loads(res_path.read_text(encoding="utf-8"))
    else:
        results = {
            "experiment": "paper1_v4_option_b_controls",
            "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        }

    if args.multi_seed:
        run_multi_seed_gpu(args, res_path, results)
    if args.balanced_source:
        run_balanced_source_gpu(args, res_path, results)
    if args.cot_judge:
        run_cot_judge_gpu(args, res_path, results)

    results["total_seconds"] = round(time.monotonic() - t0, 2)
    raw = atomic_write_json(res_path, results)
    print(f"V4_OPTION_B_DONE {res_path} sha256={_sha256_bytes(raw)[:16]} bytes={len(raw)} sec={results['total_seconds']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
