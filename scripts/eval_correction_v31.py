"""Best-of-8 Self-Correction + Weight-Free Cross-Family Verification (Track 3 v3.1).

Zero retraining. Uses already-saved `5053cf27` checkpoints on the exact same
1,000 non-cold TriviaQA OOD validation items (`seed=42`). Never touches
external sealed splits or either sealed cold domain.

Three peak-VRAM-safe phases (~16 GB peak on A100-40GB):
  Phase 1 (OLMo): generate K=8 (1 greedy + 7 sampled), self-score unique cands, unload.
  Phase 2 (Qwen): generate K=8, self-score unique cands & cross-score OLMo unique cands, unload.
  Phase 3 (OLMo): cross-score Qwen unique cands, unload.

Also runs a 10,000-resample raw-Brier & raw-ECE paired bootstrap audit on the
existing `ood_items.jsonl` outputs from `eval_ood_triviaqa.py`.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from calibration import (
    Item,
    PlattCalibrator,
    apply_platt,
    assert_no_cold_domain_leak,
    brier_score,
    canon,
    ece,
    log_loss,
    matched_coverage_curve,
    outcome,
)
from eval_ood_triviaqa import (
    _cal_from_dict,
    _ci_and_p,
    _fast_auroc,
    _fast_u2,
    _load_strict_lora_state,
    _read_jsonl,
    load_triviaqa_ood,
    paired_bootstrap_compare,
)
from run_colab import (
    _format_question_prompt,
    _set_seed,
    _sha256_bytes,
    _sha256_file,
    _single_token_id,
    _u2_at,
    run_forced_pass,
    score_native_probs,
)
from trainer import inject_lora, unwrap_lora

OOD_MODELS: Dict[str, str] = {
    "olmo2_7b": "allenai/OLMo-2-1124-7B-Instruct",
    "qwen25_7b": "Qwen/Qwen2.5-7B-Instruct",
}
VERIFIER_ARMS = ("base_native_post_yesno", "post_brier_distill_nll", "post_brier_lora")
RERANK_COVERAGES = (0.20, 0.50, 0.70)


def _sample_top_p(
    logits: torch.Tensor,
    temperature: float = 0.7,
    top_p: float = 0.95,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Nucleus (top-p) sampling returning token indices of shape (B,)."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1)
    scaled = logits.float() / float(temperature)
    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)

    # Mask tokens strictly after the cumulative probability crosses top_p.
    # Always keep the rank-0 (highest-probability) token.
    remove = cum_probs > float(top_p)
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    masked_logits = sorted_logits.masked_fill(remove, float("-inf"))
    probs = F.softmax(masked_logits, dim=-1)
    chosen_pos = torch.multinomial(probs, num_samples=1, generator=generator)
    return sorted_idx.gather(-1, chosen_pos).squeeze(-1)


@torch.no_grad()
def run_sampled_pass(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[Item],
    device: str,
    draw_idx: int,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_new_tokens: int = 16,
    batch_size: int = 64,
    use_chat_template: bool = True,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Left-padded batched top-p sampling pass recording exact unscaled (T=1) NLL."""
    model.eval()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    add_sp = not (use_chat_template and hasattr(tokenizer, "apply_chat_template"))
    gen = torch.Generator(device=device).manual_seed(int(seed) + int(draw_idx))
    records: List[Dict[str, Any]] = []

    for start in range(0, len(items), batch_size):
        chunk = list(items[start : start + batch_size])
        prompt_texts = [_format_question_prompt(tokenizer, it.prompt, use_chat_template) for it in chunk]
        enc_list = [tokenizer.encode(pt, add_special_tokens=add_sp) for pt in prompt_texts]
        max_len = max(len(ids) for ids in enc_list)
        bsz = len(chunk)

        padded_ids: List[List[int]] = []
        mask_rows: List[List[int]] = []
        pos_rows: List[List[int]] = []
        for ids in enc_list:
            pad_len = max_len - len(ids)
            padded_ids.append([pad_id] * pad_len + ids)
            mask_rows.append([0] * pad_len + [1] * len(ids))
            pos_rows.append([0] * pad_len + list(range(len(ids))))

        cur_inp = torch.tensor(padded_ids, dtype=torch.long, device=device)
        attn_mask = torch.tensor(mask_rows, dtype=torch.long, device=device)
        pos_ids = torch.tensor(pos_rows, dtype=torch.long, device=device)
        next_pos = torch.tensor([[len(ids)] for ids in enc_list], dtype=torch.long, device=device)

        gen_ids: List[List[int]] = [[] for _ in range(bsz)]
        nlls: List[List[float]] = [[] for _ in range(bsz)]
        finished: List[int] = [0] * bsz
        active = [True] * bsz
        past = None

        for step_idx in range(max_new_tokens):
            step_pos = pos_ids if step_idx == 0 else next_pos + (step_idx - 1)
            out = model(
                input_ids=cur_inp,
                attention_mask=attn_mask,
                position_ids=step_pos,
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            logits = out.logits[:, -1, :].float()
            # Unscaled (T=1.0) log-probabilities for exact compatibility with run_forced_pass.
            log_p_unscaled = F.log_softmax(logits, dim=-1)
            next_ids = _sample_top_p(logits, temperature=temperature, top_p=top_p, generator=gen)

            next_ids_list = next_ids.tolist()
            chosen_lp = log_p_unscaled.gather(-1, next_ids.unsqueeze(-1)).squeeze(-1).tolist()

            for b in range(bsz):
                if not active[b]:
                    continue
                nid = int(next_ids_list[b])
                nlls[b].append(-float(chosen_lp[b]))
                if nid == eos_id:
                    finished[b] = 1
                    active[b] = False
                    continue
                tok_text = tokenizer.decode([nid], skip_special_tokens=False)
                gen_ids[b].append(nid)
                if "\n" in tok_text:
                    finished[b] = 1
                    active[b] = False

            if not any(active):
                break
            cur_inp = next_ids.unsqueeze(1)
            attn_mask = torch.cat([attn_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=1)

        for b, it in enumerate(chunk):
            text = tokenizer.decode(gen_ids[b], skip_special_tokens=True).strip()
            fin = finished[b]
            if "\n" in text:
                text = text.splitlines()[0].strip()
                fin = 1
            sum_nll = float(sum(nlls[b]))
            mean_nll = sum_nll / max(len(nlls[b]), 1)
            st = outcome((text, fin), it.gold, aliases=it.aliases)
            records.append({
                "item_id": it.item_id,
                "gold": it.gold,
                "raw_prompt": it.prompt.strip(),
                "prompt_text": prompt_texts[b],
                "text": text,
                "finished": fin,
                "outcome": st,
                "correct": int(st == "correct"),
                "sum_nll": sum_nll,
                "mean_nll": mean_nll,
                "n_gen_tokens": len(nlls[b]),
                "draw_idx": int(draw_idx),
            })
    return records


def _paired_raw_brier_ece_bootstrap(
    y: np.ndarray,
    cand_p: np.ndarray,
    base_p: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Paired bootstrap of (cand - base) for raw Brier and raw ECE."""
    y = np.asarray(y, dtype=np.int64)
    cand_p = np.clip(np.asarray(cand_p, dtype=np.float64), 0.0, 1.0)
    base_p = np.clip(np.asarray(base_p, dtype=np.float64), 0.0, 1.0)
    n = y.shape[0]
    rng = np.random.default_rng(seed)

    pt_db = float(np.mean((cand_p - y) ** 2) - np.mean((base_p - y) ** 2))
    pt_de = float(ece(cand_p, y, n_bins=n_bins) - ece(base_p, y, n_bins=n_bins))
    sq_diff = (cand_p - y) ** 2 - (base_p - y) ** 2

    # Pre-bin probabilities for fast exact ECE resampling.
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    c_bin = np.clip(np.digitize(cand_p, edges[1:-1], right=False), 0, n_bins - 1)
    b_bin = np.clip(np.digitize(base_p, edges[1:-1], right=False), 0, n_bins - 1)
    c_diff = cand_p - y
    b_diff = base_p - y

    def _fast_binned_ece(bin_ids: np.ndarray, signed_err: np.ndarray) -> float:
        sums = np.bincount(bin_ids, weights=signed_err, minlength=n_bins)
        return float(np.sum(np.abs(sums)) / float(n))

    db_arr = np.empty(n_boot, dtype=np.float64)
    de_arr = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        db_arr[i] = float(np.mean(sq_diff[idx]))
        de_arr[i] = _fast_binned_ece(c_bin[idx], c_diff[idx]) - _fast_binned_ece(b_bin[idx], b_diff[idx])

    return {
        "n": int(n),
        "n_boot": int(n_boot),
        "delta_brier_raw": {"point": round(pt_db, 6), **_ci_and_p(db_arr)},
        "delta_ece_raw": {"point": round(pt_de, 6), **_ci_and_p(de_arr)},
    }


def run_raw_brier_ece_audit(ckpt_root: Path, ood_root: Path, n_boot: int, seed: int) -> Dict[str, Any]:
    """Run raw-Brier and raw-ECE paired bootstrap on existing TriviaQA ood_items.jsonl."""
    out: Dict[str, Any] = {}
    for mk in ("olmo2_7b", "qwen25_7b"):
        ood_path = ood_root / mk / "ood_items.jsonl"
        res_path = ckpt_root / mk / "results.json"
        if not ood_path.exists() or not res_path.exists():
            continue
        rows = _read_jsonl(ood_path)
        res_json = json.loads(res_path.read_text(encoding="utf-8"))
        y = np.asarray([int(r["orig_correct"]) for r in rows], dtype=np.int64)
        cand_raw = np.asarray([float(r["arms"]["post_brier_lora"]["prob_orig"]) for r in rows], dtype=np.float64)

        nll_cal = _cal_from_dict(res_json["base_controls"]["base_sum_nll"]["calibrator"])
        mnll_cal = _cal_from_dict(res_json["base_controls"]["base_mean_nll"]["calibrator"])
        baselines: Dict[str, np.ndarray] = {
            "base_sum_nll_popqa_platt": apply_platt(nll_cal, [-float(r["base_sum_nll"]) for r in rows]),
            "base_mean_nll_popqa_platt": apply_platt(mnll_cal, [-float(r["base_mean_nll"]) for r in rows]),
            "post_brier_head_only_raw": np.asarray([float(r["arms"]["post_brier_head_only"]["prob_orig"]) for r in rows], dtype=np.float64),
            "post_brier_distill_nll_raw": np.asarray([float(r["arms"]["post_brier_distill_nll"]["prob_orig"]) for r in rows], dtype=np.float64),
        }
        comps: Dict[str, Any] = {}
        for bname, bp in baselines.items():
            comps[f"post_brier_lora_vs_{bname}"] = _paired_raw_brier_ece_bootstrap(
                y, cand_raw, bp, n_boot=n_boot, seed=seed
            )
        out[mk] = {
            "n": int(len(y)),
            "cand_raw_brier": round(brier_score(cand_raw, y), 6),
            "cand_raw_ece": round(ece(cand_raw, y, n_bins=10), 6),
            "comparisons": comps,
        }
    return out


def _dedup_candidates(items_cands: Sequence[List[Dict[str, Any]]]) -> Tuple[List[Tuple[int, str]], Dict[Tuple[int, str], int]]:
    """Return ordered unique (item_idx, cand_text) list and lookup index."""
    uniq: List[Tuple[int, str]] = []
    lookup: Dict[Tuple[int, str], int] = {}
    for item_idx, cands in enumerate(items_cands):
        for c in cands:
            key = (int(item_idx), str(c["text"]))
            if key not in lookup:
                lookup[key] = len(uniq)
                uniq.append(key)
    return uniq, lookup


def _score_unique_with_verifier_model(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[Item],
    uniq_keys: Sequence[Tuple[int, str]],
    ckpt_dir: Path,
    yes_id: int,
    no_id: int,
    device: str,
    batch_size: int,
    use_chat: bool,
    lora_r: int,
    lora_alpha: float,
    tag: str,
) -> Dict[str, np.ndarray]:
    """Score unique (item_idx, cand_text) pairs under all 3 verifier arms of one model."""
    # IMPORTANT: build prompt_text using THIS verifier model's own chat template!
    prompt_cache: Dict[int, str] = {}
    recs: List[Dict[str, Any]] = []
    for item_idx, text in uniq_keys:
        if item_idx not in prompt_cache:
            prompt_cache[item_idx] = _format_question_prompt(tokenizer, items[item_idx].prompt, use_chat)
        recs.append({
            "raw_prompt": items[item_idx].prompt.strip(),
            "prompt_text": prompt_cache[item_idx],
            "text": text,
        })

    out_logits: Dict[str, np.ndarray] = {}
    for arm in VERIFIER_ARMS:
        t_a = time.monotonic()
        if arm == "base_native_post_yesno":
            _, logits = score_native_probs(
                model, tokenizer, recs, yes_id, no_id, True, device,
                batch_size=batch_size, return_logits=True, use_chat_template=use_chat,
            )
        else:
            ckpt_path = ckpt_dir / f"{arm}_lora.pt"
            inject_lora(model, r=lora_r, alpha=lora_alpha)
            _load_strict_lora_state(model, ckpt_path, device)
            model.eval()
            if hasattr(model.config, "use_cache"):
                model.config.use_cache = True
            _, logits = score_native_probs(
                model, tokenizer, recs, yes_id, no_id, True, device,
                batch_size=batch_size, return_logits=True, use_chat_template=use_chat,
            )
            unwrap_lora(model)
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        out_logits[arm] = np.asarray(logits, dtype=np.float64)
        print(f"  [{tag}] scored {len(recs)} unique cands with {arm} in {time.monotonic() - t_a:.1f}s", flush=True)
    return out_logits


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_cands_jsonl(path: Path) -> List[List[Dict[str, Any]]]:
    rows = _read_jsonl(path)
    return [r["candidates"] for r in rows]


def _select_majority_vote(cands: Sequence[Dict[str, Any]]) -> Tuple[int, float]:
    """Self-consistency@K by canon(text) over valid non-empty answers; tie-break by lowest sum_nll."""
    counts: Counter[str] = Counter()
    keys: List[str] = []
    for c in cands:
        ck = canon(str(c["text"])).replace("'", "")
        valid = bool(c["finished"]) and bool(ck)
        keys.append(ck if valid else "")
        if valid:
            counts[ck] += 1

    if not counts:
        best_i = min(range(len(cands)), key=lambda i: (float(cands[i]["sum_nll"]), i))
        return best_i, 0.0

    best_key = max(
        counts.keys(),
        key=lambda k: (
            counts[k],
            -min(float(cands[i]["sum_nll"]) for i in range(len(cands)) if keys[i] == k),
        ),
    )
    best_idx = min(
        (i for i in range(len(cands)) if keys[i] == best_key),
        key=lambda i: (float(cands[i]["sum_nll"]), i),
    )
    return best_idx, float(counts[best_key]) / float(len(cands))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _best_u2_threshold(scores: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Max U_2 (+1/-2) over sorted unique score thresholds (or abstain all = 0)."""
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y[order]
    n = len(y)
    cum_hits = np.cumsum(y_sorted == 1)
    k = np.arange(1, n + 1)
    cum_wrong = k - cum_hits
    u2_vals = cum_hits - 2 * cum_wrong
    # Only evaluate cuts where score changes so tied scores are accepted/rejected together.
    cut_mask = np.ones(n, dtype=bool)
    if n > 1:
        cut_mask[:-1] = s_sorted[:-1] != s_sorted[1:]
    valid_idx = np.flatnonzero(cut_mask)
    best_u2 = 0.0
    best_k = 0
    best_thr: float | None = None
    for vi in valid_idx:
        val = float(u2_vals[vi])
        if val > best_u2:
            best_u2 = val
            best_k = int(vi + 1)
            best_thr = float(s_sorted[vi])
    return {
        "best_u2": round(best_u2, 1),
        "best_coverage": round(best_k / float(n), 4),
        "best_threshold": None if best_thr is None else round(best_thr, 6),
    }


def _selector_metrics(
    name: str,
    chosen_y: np.ndarray,
    greedy_y: np.ndarray,
    scores: np.ndarray | None,
    probs: np.ndarray | None,
) -> Dict[str, Any]:
    fixes = int(np.sum((greedy_y == 0) & (chosen_y == 1)))
    harms = int(np.sum((greedy_y == 1) & (chosen_y == 0)))
    acc = float(np.mean(chosen_y))
    g_acc = float(np.mean(greedy_y))
    out: Dict[str, Any] = {
        "name": name,
        "acc": round(acc, 4),
        "correct": int(np.sum(chosen_y)),
        "delta_vs_greedy_pp": round(100.0 * (acc - g_acc), 2),
        "fixes": fixes,
        "harms": harms,
        "net_fixes": fixes - harms,
    }
    if scores is not None and 0 < int(np.sum(chosen_y == 1)) < len(chosen_y):
        curve = matched_coverage_curve(scores, chosen_y, coverages=RERANK_COVERAGES)
        out["sel_auroc"] = round(_fast_auroc(scores, chosen_y), 6)
        out["sel_u2_20"] = round(_u2_at({"curve": curve}, 0.20), 1)
        out["sel_u2_50"] = round(_u2_at({"curve": curve}, 0.50), 1)
        out["sel_u2_70"] = round(_u2_at({"curve": curve}, 0.70), 1)
        out["sel_best_u2"] = _best_u2_threshold(scores, chosen_y)
    if probs is not None:
        out["sel_brier"] = round(brier_score(probs, chosen_y), 6)
        out["sel_ece"] = round(ece(probs, chosen_y, n_bins=10), 6)
    return out


def paired_acc_bootstrap(
    cand_y: np.ndarray,
    base_y: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap of accuracy difference (cand - base) in percentage points."""
    cand_y = np.asarray(cand_y, dtype=np.int64)
    base_y = np.asarray(base_y, dtype=np.int64)
    diff = (cand_y - base_y).astype(np.float64) * 100.0
    n = diff.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(diff[idx], axis=1)
    pt = float(np.mean(diff))
    return {
        "delta_acc_pp": round(pt, 3),
        "ci95_pp": [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)],
        "p_two_sided": round(float(min(1.0, 2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0)))), 6),
        "fixes_vs_base": int(np.sum((base_y == 0) & (cand_y == 1))),
        "harms_vs_base": int(np.sum((base_y == 1) & (cand_y == 0))),
    }


def _evaluate_pool(
    gen_key: str,
    cross_key: str,
    items_cands: Sequence[List[Dict[str, Any]]],
    gen_results_json: Dict[str, Any],
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """Evaluate Part A (greedy cross-family detection) and Part B (Best-of-8 correction)."""
    n = len(items_cands)
    greedy_cands = [cs[0] for cs in items_cands]
    greedy_y = np.asarray([int(c["correct"]) for c in greedy_cands], dtype=np.int64)

    # Part A: Weight-free cross-family error detection on greedy answers
    nll_cal = _cal_from_dict(gen_results_json["base_controls"]["base_sum_nll"]["calibrator"])
    own_sum_nll_p = apply_platt(nll_cal, [-float(c["sum_nll"]) for c in greedy_cands])
    own_base_p = np.asarray([float(c["scores"][gen_key]["base_native_post_yesno"]["prob"]) for c in greedy_cands], dtype=np.float64)
    own_lora_p = np.asarray([float(c["scores"][gen_key]["post_brier_lora"]["prob"]) for c in greedy_cands], dtype=np.float64)
    own_dist_p = np.asarray([float(c["scores"][gen_key]["post_brier_distill_nll"]["prob"]) for c in greedy_cands], dtype=np.float64)
    cross_base_p = np.asarray([float(c["scores"][cross_key]["base_native_post_yesno"]["prob"]) for c in greedy_cands], dtype=np.float64)
    cross_lora_p = np.asarray([float(c["scores"][cross_key]["post_brier_lora"]["prob"]) for c in greedy_cands], dtype=np.float64)
    cross_dist_p = np.asarray([float(c["scores"][cross_key]["post_brier_distill_nll"]["prob"]) for c in greedy_cands], dtype=np.float64)
    ens_p = 0.5 * own_lora_p + 0.5 * cross_lora_p

    def _det_summary(probs: np.ndarray) -> Dict[str, Any]:
        c = matched_coverage_curve(probs, greedy_y, coverages=RERANK_COVERAGES)
        return {
            "auroc": round(_fast_auroc(probs, greedy_y), 6),
            "brier": round(brier_score(probs, greedy_y), 6),
            "ece": round(ece(probs, greedy_y, n_bins=10), 6),
            "u2_50": round(_u2_at({"curve": c}, 0.50), 1),
            "u2_70": round(_u2_at({"curve": c}, 0.70), 1),
        }

    greedy_detection = {
        "n": int(n),
        "base_acc": round(float(np.mean(greedy_y)), 4),
        "metrics": {
            "own_sum_nll": _det_summary(own_sum_nll_p),
            "own_base_native_post_yesno": _det_summary(own_base_p),
            "own_post_brier_distill_nll": _det_summary(own_dist_p),
            "own_post_brier_lora": _det_summary(own_lora_p),
            "cross_base_native_post_yesno": _det_summary(cross_base_p),
            "cross_post_brier_distill_nll": _det_summary(cross_dist_p),
            "cross_post_brier_lora": _det_summary(cross_lora_p),
            "ensemble_post_brier_lora": _det_summary(ens_p),
        },
        "bootstrap": {
            "cross_post_brier_vs_cross_base_native": paired_bootstrap_compare(
                greedy_y, cross_lora_p, cross_base_p, n_boot=n_boot, seed=seed, u2_cov=0.50
            ),
            "cross_post_brier_vs_own_sum_nll": paired_bootstrap_compare(
                greedy_y, cross_lora_p, own_sum_nll_p, n_boot=n_boot, seed=seed, u2_cov=0.50
            ),
            "ensemble_vs_own_post_brier": paired_bootstrap_compare(
                greedy_y, ens_p, own_lora_p, n_boot=n_boot, seed=seed, u2_cov=0.50
            ),
        },
    }

    # Part B: Best-of-8 Error Correction on identical K=8 pool
    chosen_y: Dict[str, np.ndarray] = {}
    selectors: Dict[str, Any] = {}

    # 1. greedy
    chosen_y["greedy"] = greedy_y
    selectors["greedy"] = _selector_metrics("greedy", greedy_y, greedy_y, own_lora_p, own_lora_p)

    # 2. oracle_pass_at_8
    oracle_y = np.asarray([int(any(int(c["correct"]) == 1 for c in cs)) for cs in items_cands], dtype=np.int64)
    chosen_y["oracle_pass_at_8"] = oracle_y
    selectors["oracle_pass_at_8"] = _selector_metrics("oracle_pass_at_8", oracle_y, greedy_y, None, None)

    # 3. majority_vote (SC@8)
    mv_idx, mv_frac = zip(*[_select_majority_vote(cs) for cs in items_cands])
    mv_y = np.asarray([int(items_cands[i][mv_idx[i]]["correct"]) for i in range(n)], dtype=np.int64)
    mv_p = np.asarray(mv_frac, dtype=np.float64)
    chosen_y["majority_vote"] = mv_y
    selectors["majority_vote"] = _selector_metrics("majority_vote", mv_y, greedy_y, mv_p, mv_p)

    # 4. min_sum_nll
    sn_idx = [min(range(len(cs)), key=lambda j: (float(cs[j]["sum_nll"]), j)) for cs in items_cands]
    sn_y = np.asarray([int(items_cands[i][sn_idx[i]]["correct"]) for i in range(n)], dtype=np.int64)
    sn_s = np.asarray([-float(items_cands[i][sn_idx[i]]["sum_nll"]) for i in range(n)], dtype=np.float64)
    sn_p = apply_platt(nll_cal, sn_s)
    chosen_y["min_sum_nll"] = sn_y
    selectors["min_sum_nll"] = _selector_metrics("min_sum_nll", sn_y, greedy_y, sn_p, sn_p)

    # 5. min_mean_nll
    mn_idx = [min(range(len(cs)), key=lambda j: (float(cs[j]["mean_nll"]), j)) for cs in items_cands]
    mn_y = np.asarray([int(items_cands[i][mn_idx[i]]["correct"]) for i in range(n)], dtype=np.int64)
    mn_s = np.asarray([-float(items_cands[i][mn_idx[i]]["mean_nll"]) for i in range(n)], dtype=np.float64)
    chosen_y["min_mean_nll"] = mn_y
    selectors["min_mean_nll"] = _selector_metrics("min_mean_nll", mn_y, greedy_y, mn_s, None)

    # 6-10. Single-verifier logit selectors
    for sel_name, who, arm in (
        ("self_base_native_post", gen_key, "base_native_post_yesno"),
        ("self_post_brier_distill_nll", gen_key, "post_brier_distill_nll"),
        ("self_post_brier_lora", gen_key, "post_brier_lora"),
        ("cross_base_native_post", cross_key, "base_native_post_yesno"),
        ("cross_post_brier_lora", cross_key, "post_brier_lora"),
    ):
        idxs = [max(range(len(cs)), key=lambda j: (float(cs[j]["scores"][who][arm]["logit"]), -j)) for cs in items_cands]
        cy = np.asarray([int(items_cands[i][idxs[i]]["correct"]) for i in range(n)], dtype=np.int64)
        cp = np.asarray([float(items_cands[i][idxs[i]]["scores"][who][arm]["prob"]) for i in range(n)], dtype=np.float64)
        chosen_y[sel_name] = cy
        selectors[sel_name] = _selector_metrics(sel_name, cy, greedy_y, cp, cp)

    # 11. ensemble_post_brier_lora (0.5 * p_self + 0.5 * p_cross)
    ens_idx = [
        max(
            range(len(cs)),
            key=lambda j: (
                0.5 * float(cs[j]["scores"][gen_key]["post_brier_lora"]["prob"])
                + 0.5 * float(cs[j]["scores"][cross_key]["post_brier_lora"]["prob"]),
                -j,
            ),
        )
        for cs in items_cands
    ]
    ens_y = np.asarray([int(items_cands[i][ens_idx[i]]["correct"]) for i in range(n)], dtype=np.int64)
    ens_sel_p = np.asarray(
        [
            0.5 * float(items_cands[i][ens_idx[i]]["scores"][gen_key]["post_brier_lora"]["prob"])
            + 0.5 * float(items_cands[i][ens_idx[i]]["scores"][cross_key]["post_brier_lora"]["prob"])
            for i in range(n)
        ],
        dtype=np.float64,
    )
    chosen_y["ensemble_post_brier_lora"] = ens_y
    selectors["ensemble_post_brier_lora"] = _selector_metrics("ensemble_post_brier_lora", ens_y, greedy_y, ens_sel_p, ens_sel_p)

    # Paired accuracy bootstrap matrix
    acc_pairs = [
        ("self_post_brier_lora", "greedy"),
        ("self_post_brier_lora", "majority_vote"),
        ("self_post_brier_lora", "min_sum_nll"),
        ("self_post_brier_lora", "self_base_native_post"),
        ("self_post_brier_lora", "self_post_brier_distill_nll"),
        ("cross_post_brier_lora", "greedy"),
        ("cross_post_brier_lora", "majority_vote"),
        ("cross_post_brier_lora", "min_sum_nll"),
        ("cross_post_brier_lora", "cross_base_native_post"),
        ("cross_post_brier_lora", "self_post_brier_lora"),
        ("ensemble_post_brier_lora", "greedy"),
        ("ensemble_post_brier_lora", "majority_vote"),
        ("ensemble_post_brier_lora", "self_post_brier_lora"),
        ("ensemble_post_brier_lora", "cross_post_brier_lora"),
    ]
    acc_boot: Dict[str, Any] = {}
    for cand_k, base_k in acc_pairs:
        acc_boot[f"{cand_k}_vs_{base_k}"] = paired_acc_bootstrap(
            chosen_y[cand_k], chosen_y[base_k], n_boot=n_boot, seed=seed
        )

    avg_unique = float(np.mean([len({c["text"] for c in cs}) for cs in items_cands]))
    return {
        "generator": gen_key,
        "cross_verifier": cross_key,
        "n_items": int(n),
        "k_candidates": int(len(items_cands[0])) if items_cands else 0,
        "avg_unique_texts_per_item": round(avg_unique, 3),
        "greedy_detection": greedy_detection,
        "best_of_8_selectors": selectors,
        "best_of_8_bootstrap": acc_boot,
    }


def _attach_scores(
    items_cands: List[List[Dict[str, Any]]],
    lookup: Dict[Tuple[int, str], int],
    verifier_key: str,
    logits_by_arm: Dict[str, np.ndarray],
) -> None:
    probs_by_arm = {arm: _sigmoid_np(arr) for arm, arr in logits_by_arm.items()}
    for item_idx, cs in enumerate(items_cands):
        for c in cs:
            uid = lookup[(int(item_idx), str(c["text"]))]
            c.setdefault("scores", {})[verifier_key] = {
                arm: {
                    "logit": round(float(logits_by_arm[arm][uid]), 6),
                    "prob": round(float(probs_by_arm[arm][uid]), 6),
                }
                for arm in VERIFIER_ARMS
            }


def _save_cands_jsonl(path: Path, items: Sequence[Item], items_cands: Sequence[List[Dict[str, Any]]]) -> None:
    lines = []
    for it, cs in zip(items, items_cands):
        lines.append(json.dumps({
            "item_id": it.item_id,
            "gold": it.gold,
            "candidates": cs,
        }))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _generate_pool(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[Item],
    device: str,
    k_cands: int,
    temperature: float,
    top_p: float,
    batch_size: int,
    use_chat: bool,
    seed: int,
    tag: str,
) -> List[List[Dict[str, Any]]]:
    t0 = time.monotonic()
    greedy = run_forced_pass(
        model, tokenizer, items, device, batch_size=batch_size, use_chat_template=use_chat
    )
    pool: List[List[Dict[str, Any]]] = [
        [{
            "draw_idx": 0,
            "text": r["text"],
            "finished": int(r["finished"]),
            "outcome": r["outcome"],
            "correct": int(r["correct"]),
            "sum_nll": round(float(r["sum_nll"]), 6),
            "mean_nll": round(float(r["mean_nll"]), 6),
        }]
        for r in greedy
    ]
    print(
        f"  [{tag}] draw 0 (greedy) acc={np.mean([r['correct'] for r in greedy]):.4f} in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    for d in range(1, k_cands):
        td = time.monotonic()
        sampled = run_sampled_pass(
            model, tokenizer, items, device, draw_idx=d,
            temperature=temperature, top_p=top_p,
            batch_size=batch_size, use_chat_template=use_chat, seed=seed,
        )
        for i, r in enumerate(sampled):
            pool[i].append({
                "draw_idx": int(d),
                "text": r["text"],
                "finished": int(r["finished"]),
                "outcome": r["outcome"],
                "correct": int(r["correct"]),
                "sum_nll": round(float(r["sum_nll"]), 6),
                "mean_nll": round(float(r["mean_nll"]), 6),
            })
        print(
            f"  [{tag}] draw {d}/{k_cands - 1} acc={np.mean([r['correct'] for r in sampled]):.4f} in {time.monotonic() - td:.1f}s",
            flush=True,
        )
    oracle = float(np.mean([any(c["correct"] == 1 for c in cs) for cs in pool]))
    uniq_cnt = sum(len({c["text"] for c in cs}) for cs in pool)
    print(f"  [{tag}] pool ready in {time.monotonic() - t0:.1f}s | oracle@{k_cands}={oracle:.4f} | total_unique={uniq_cnt}", flush=True)
    return pool


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 3 v3.1 Best-of-8 Self-Correction + Cross-Family Verification")
    parser.add_argument("--ckpt-root", required=True)
    parser.add_argument("--ood-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ood-items", type=int, default=1000)
    parser.add_argument("--k-cands", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--score-batch-size", type=int, default=32)
    parser.add_argument("--infer-batch-size", type=int, default=64)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-pools", action="store_true", help="Load existing phase1/phase2 pools from --out-dir and run only cross-scoring + eval.")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy import

    t0 = time.monotonic()
    _set_seed(args.seed)
    ckpt_root = Path(args.ckpt_root)
    ood_root = Path(args.ood_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step A: Raw-Brier & Raw-ECE paired bootstrap audit on existing ood_items.jsonl
    print("=== Raw-Brier & Raw-ECE Paired Bootstrap Audit ===", flush=True)
    raw_audit = run_raw_brier_ece_audit(ckpt_root, ood_root, n_boot=args.n_boot, seed=args.seed)
    for mk, mobj in raw_audit.items():
        print(f"  [{mk}] post_brier_lora raw brier={mobj['cand_raw_brier']:.4f} ece={mobj['cand_raw_ece']:.4f}", flush=True)
        for cname, cobj in mobj["comparisons"].items():
            db = cobj["delta_brier_raw"]
            de = cobj["delta_ece_raw"]
            print(
                f"    {cname}: dBrier_raw={db['point']:+.4f} {db['ci95']} p={db['p_two_sided']:.4f} | "
                f"dECE_raw={de['point']:+.4f} {de['ci95']} p={de['p_two_sided']:.4f}",
                flush=True,
            )

    # Load exact same 1,000 non-cold TriviaQA OOD validation items
    ood_items, ood_meta = load_triviaqa_ood(args.ood_items, seed=args.seed)
    assert_no_cold_domain_leak(ood_items)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    cfgs: Dict[str, Dict[str, Any]] = {}
    res_jsons: Dict[str, Dict[str, Any]] = {}
    for mk in ("olmo2_7b", "qwen25_7b"):
        rj = json.loads((ckpt_root / mk / "results.json").read_text(encoding="utf-8"))
        res_jsons[mk] = rj
        cfgs[mk] = rj["config"]

    def _load_model_tok(mk: str):
        model_id = OOD_MODELS[mk]
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        yes_id = _single_token_id(tok, "YES")
        no_id = _single_token_id(tok, "NO")
        mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
        mdl.eval()
        for p in mdl.parameters():
            p.requires_grad_(False)
        return mdl, tok, yes_id, no_id

    olmo_use_chat = bool(cfgs["olmo2_7b"].get("chat_template", True))
    qwen_use_chat = bool(cfgs["qwen25_7b"].get("chat_template", True))
    olmo_r = int(cfgs["olmo2_7b"].get("lora_r", 16))
    olmo_a = float(cfgs["olmo2_7b"].get("lora_alpha", 32.0))
    qwen_r = int(cfgs["qwen25_7b"].get("lora_r", 16))
    qwen_a = float(cfgs["qwen25_7b"].get("lora_alpha", 32.0))

    p1_path = out_dir / "olmo_cands_phase1.jsonl"
    p2_path = out_dir / "qwen_cands_phase2.jsonl"

    if args.resume_from_pools and p1_path.exists() and p2_path.exists():
        print("=== Resuming from saved phase1/phase2 pools ===", flush=True)
        olmo_cands = _load_cands_jsonl(p1_path)
        qwen_cands = _load_cands_jsonl(p2_path)
        olmo_uniq, olmo_lookup = _dedup_candidates(olmo_cands)
        qwen_uniq, qwen_lookup = _dedup_candidates(qwen_cands)
        print(f"  loaded olmo={len(olmo_cands)} ({len(olmo_uniq)} uniq), qwen={len(qwen_cands)} ({len(qwen_uniq)} uniq)", flush=True)

        # Cross-score OLMo with Qwen
        qwen_m, qwen_tok, qwen_y, qwen_n = _load_model_tok("qwen25_7b")
        olmo_cross_logits = _score_unique_with_verifier_model(
            qwen_m, qwen_tok, ood_items, olmo_uniq, ckpt_root / "qwen25_7b",
            qwen_y, qwen_n, device, args.score_batch_size, qwen_use_chat, qwen_r, qwen_a,
            tag="qwen->olmo",
        )
        _attach_scores(olmo_cands, olmo_lookup, "qwen25_7b", olmo_cross_logits)
        del qwen_m, qwen_tok
        _free_cuda()
    else:
        # Phase 1: OLMo generate K=8 + self-score unique cands
        print("=== Phase 1: OLMo-2-7B generate K=8 + self-score ===", flush=True)
        olmo_m, olmo_tok, olmo_y, olmo_n = _load_model_tok("olmo2_7b")
        olmo_cands = _generate_pool(
            olmo_m, olmo_tok, ood_items, device,
            k_cands=args.k_cands, temperature=args.temperature, top_p=args.top_p,
            batch_size=args.infer_batch_size, use_chat=olmo_use_chat, seed=args.seed, tag="olmo2_7b",
        )
        olmo_uniq, olmo_lookup = _dedup_candidates(olmo_cands)
        olmo_self_logits = _score_unique_with_verifier_model(
            olmo_m, olmo_tok, ood_items, olmo_uniq, ckpt_root / "olmo2_7b",
            olmo_y, olmo_n, device, args.score_batch_size, olmo_use_chat, olmo_r, olmo_a,
            tag="olmo->olmo",
        )
        _attach_scores(olmo_cands, olmo_lookup, "olmo2_7b", olmo_self_logits)
        _save_cands_jsonl(p1_path, ood_items, olmo_cands)
        del olmo_m, olmo_tok
        _free_cuda()

        # Phase 2: Qwen generate K=8 + self-score unique cands + cross-score OLMo unique cands
        print("=== Phase 2: Qwen2.5-7B generate K=8 + self-score + cross-score OLMo ===", flush=True)
        qwen_m, qwen_tok, qwen_y, qwen_n = _load_model_tok("qwen25_7b")
        qwen_cands = _generate_pool(
            qwen_m, qwen_tok, ood_items, device,
            k_cands=args.k_cands, temperature=args.temperature, top_p=args.top_p,
            batch_size=args.infer_batch_size, use_chat=qwen_use_chat, seed=args.seed + 1000, tag="qwen25_7b",
        )
        qwen_uniq, qwen_lookup = _dedup_candidates(qwen_cands)
        qwen_self_logits = _score_unique_with_verifier_model(
            qwen_m, qwen_tok, ood_items, qwen_uniq, ckpt_root / "qwen25_7b",
            qwen_y, qwen_n, device, args.score_batch_size, qwen_use_chat, qwen_r, qwen_a,
            tag="qwen->qwen",
        )
        _attach_scores(qwen_cands, qwen_lookup, "qwen25_7b", qwen_self_logits)
        olmo_cross_logits = _score_unique_with_verifier_model(
            qwen_m, qwen_tok, ood_items, olmo_uniq, ckpt_root / "qwen25_7b",
            qwen_y, qwen_n, device, args.score_batch_size, qwen_use_chat, qwen_r, qwen_a,
            tag="qwen->olmo",
        )
        _attach_scores(olmo_cands, olmo_lookup, "qwen25_7b", olmo_cross_logits)
        _save_cands_jsonl(p2_path, ood_items, qwen_cands)
        del qwen_m, qwen_tok
        _free_cuda()

    # Phase 3: OLMo cross-score Qwen unique cands (scoring only)
    print("=== Phase 3: OLMo-2-7B cross-score Qwen ===", flush=True)
    olmo_m, olmo_tok, olmo_y, olmo_n = _load_model_tok("olmo2_7b")
    qwen_cross_logits = _score_unique_with_verifier_model(
        olmo_m, olmo_tok, ood_items, qwen_uniq, ckpt_root / "olmo2_7b",
        olmo_y, olmo_n, device, args.score_batch_size, olmo_use_chat, olmo_r, olmo_a,
        tag="olmo->qwen",
    )
    _attach_scores(qwen_cands, qwen_lookup, "olmo2_7b", qwen_cross_logits)
    del olmo_m, olmo_tok
    _free_cuda()

    # Save final scored pools & remove phase intermediates
    _save_cands_jsonl(out_dir / "olmo_scored_cands.jsonl", ood_items, olmo_cands)
    _save_cands_jsonl(out_dir / "qwen_scored_cands.jsonl", ood_items, qwen_cands)
    for tmp_name in ("olmo_cands_phase1.jsonl", "qwen_cands_phase2.jsonl"):
        p_tmp = out_dir / tmp_name
        if p_tmp.exists():
            p_tmp.unlink()

    # Evaluate Part A & Part B for both candidate pools
    print("=== Evaluating Head-to-Head Matrix ===", flush=True)
    olmo_eval = _evaluate_pool("olmo2_7b", "qwen25_7b", olmo_cands, res_jsons["olmo2_7b"], args.n_boot, args.seed)
    qwen_eval = _evaluate_pool("qwen25_7b", "olmo2_7b", qwen_cands, res_jsons["qwen25_7b"], args.n_boot, args.seed)

    for ev in (olmo_eval, qwen_eval):
        print(f"--- POOL: {ev['generator']} (cross={ev['cross_verifier']}, avg_uniq={ev['avg_unique_texts_per_item']}) ---", flush=True)
        for k, m in ev["greedy_detection"]["metrics"].items():
            print(f"  [DET {k:28s}] a={m['auroc']:.4f} b={m['brier']:.4f} e={m['ece']:.4f} u2@50={m['u2_50']:+.0f}", flush=True)
        for k, s in ev["best_of_8_selectors"].items():
            b_s = f" b={s['sel_brier']:.4f} e={s['sel_ece']:.4f}" if "sel_brier" in s else ""
            a_s = f" a={s['sel_auroc']:.4f} u2@50={s['sel_u2_50']:+.0f} best={s['sel_best_u2']['best_u2']:+.0f}" if "sel_auroc" in s else ""
            print(
                f"  [BO8 {k:28s}] acc={s['acc']:.4f} ({s['delta_vs_greedy_pp']:+.2f}pp) "
                f"fix={s['fixes']} harm={s['harms']} net={s['net_fixes']:+d}{a_s}{b_s}",
                flush=True,
            )

    out_obj: Dict[str, Any] = {
        "config": vars(args),
        "ood_dataset_info": ood_meta,
        "raw_brier_ece_audit": raw_audit,
        "pools": {
            "olmo2_7b": olmo_eval,
            "qwen25_7b": qwen_eval,
        },
        "total_seconds": round(time.monotonic() - t0, 2),
    }
    res_bytes = json.dumps(out_obj, indent=2, sort_keys=True).encode("utf-8")
    res_path = out_dir / "correction_results.json"
    res_path.write_bytes(res_bytes)

    manifest_lines = [
        f"{_sha256_file(p)}  {p.name}"
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (out_dir / "SHA256SUMS").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"TRACK3_CORRECTION_DONE {res_path} sha256={_sha256_bytes(res_bytes)[:16]} seconds={out_obj['total_seconds']}", flush=True)


if __name__ == "__main__":
    main()
