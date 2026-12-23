"""Paired bootstrap audit on PopQA screen + zero-shot TriviaQA OOD transfer for Track 3 v3.1.

Zero retraining. Loads saved `5053cf27` LoRA / head checkpoints, never touches
external sealed splits, and strictly blocks sealed cold OOD domains
(national capitals & chemical elements).

Usage (on Colab GPU):
  python eval_ood_triviaqa.py \
    --model allenai/OLMo-2-1124-7B-Instruct \
    --ckpt-dir __REPO_SCRIPTS__1_5053cf27/olmo2_7b \
    --out-dir __REPO_SCRIPTS__1_5053cf27/ood_triviaqa/olmo2_7b
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from calibration import (
    Item,
    PlattCalibrator,
    apply_platt,
    assert_no_cold_domain_leak,
    brier_score,
    ece,
    fit_platt_calibrator,
    log_loss,
    matched_coverage_curve,
)
from run_colab import (
    ALL_ARMS,
    _cal_to_dict,
    _is_cold_text,
    _set_seed,
    _sha256_bytes,
    _sha256_file,
    _single_token_id,
    _u2_at,
    run_forced_pass,
    score_native_probs,
)
from trainer import PostAnswerHead, inject_lora, unwrap_lora

OOD_COVERAGES = (0.10, 0.20, 0.30, 0.50, 0.70)
_COLD_WORD_RE = re.compile(r"\b(?:capital|capitals|atomic|element|elements|periodic)\b", re.IGNORECASE)


def _cal_from_dict(d: Dict[str, Any]) -> PlattCalibrator:
    return PlattCalibrator(
        coef=float(d["coef"]),
        intercept=float(d["intercept"]),
        mean=float(d["mean"]),
        std=float(d["std"]),
    )


def _eval_metrics_cov(probs: Sequence[float], labels: Sequence[int], coverages: Sequence[float]) -> Dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    out: Dict[str, Any] = {
        "n": int(len(y)),
        "pos_rate": round(float(np.mean(y)), 4),
        "brier": round(brier_score(p, y), 6),
        "log_loss": round(log_loss(p, y), 6),
        "ece": round(ece(p, y, n_bins=10), 6),
        "curve": matched_coverage_curve(p, y, coverages=coverages),
    }
    if 0 < int(np.sum(y == 1)) < len(y):
        out["auroc"] = round(_fast_auroc(p, y), 6)
    else:
        out["auroc"] = None
    return out


def _fast_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney AUROC using vectorized NumPy."""
    n = scores.shape[0]
    n_pos = int(np.sum(labels == 1))
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires both classes")
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = labels[order]

    # Fast exact path when there are no ties.
    diffs = s_sorted[1:] != s_sorted[:-1]
    if bool(np.all(diffs)):
        pos_ranks = np.nonzero(y_sorted == 1)[0] + 1.0
        sum_pos_ranks = float(np.sum(pos_ranks))
    else:
        # Group boundaries where value changes.
        idx = np.flatnonzero(diffs)
        starts = np.concatenate(([0], idx + 1))
        ends = np.concatenate((idx + 1, [n]))  # exclusive
        avg_ranks = 0.5 * ((starts + 1.0) + ends)
        group_counts = ends - starts
        ranks = np.repeat(avg_ranks, group_counts)
        sum_pos_ranks = float(np.sum(ranks[y_sorted == 1]))
    return (sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


def _fast_u2(scores: np.ndarray, labels: np.ndarray, cov: float) -> float:
    n = scores.shape[0]
    k = max(0, min(n, int(round(cov * n))))
    if k == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    sel = labels[order[:k]]
    hits = int(np.sum(sel == 1))
    wrong = k - hits
    return float(hits - 2 * wrong)


def _ci_and_p(diffs: np.ndarray) -> Dict[str, Any]:
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_le0 = float(np.mean(diffs <= 0.0))
    p_ge0 = float(np.mean(diffs >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le0, p_ge0)))
    return {
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "p_two_sided": round(p_two, 6),
        "p_gt0": round(float(np.mean(diffs > 0.0)), 6),
    }


def paired_bootstrap_compare(
    y: np.ndarray,
    cand_probs: np.ndarray,
    base_probs: np.ndarray,
    cand_brier_probs: np.ndarray | None = None,
    base_brier_probs: np.ndarray | None = None,
    n_boot: int = 10000,
    seed: int = 42,
    u2_cov: float = 0.20,
) -> Dict[str, Any]:
    """Paired bootstrap of (candidate - baseline) for AUROC, Brier, and U_2@u2_cov."""
    y = np.asarray(y, dtype=np.int64)
    cand_probs = np.asarray(cand_probs, dtype=np.float64)
    base_probs = np.asarray(base_probs, dtype=np.float64)
    cb = cand_probs if cand_brier_probs is None else np.asarray(cand_brier_probs, dtype=np.float64)
    bb = base_probs if base_brier_probs is None else np.asarray(base_brier_probs, dtype=np.float64)
    n = y.shape[0]
    rng = np.random.default_rng(seed)

    pt_da = _fast_auroc(cand_probs, y) - _fast_auroc(base_probs, y)
    pt_db = float(np.mean((cb - y) ** 2) - np.mean((bb - y) ** 2))
    pt_du = _fast_u2(cand_probs, y, u2_cov) - _fast_u2(base_probs, y, u2_cov)

    da_list: List[float] = []
    db_list: List[float] = []
    du_list: List[float] = []
    skipped = 0

    sq_diff = (cb - y) ** 2 - (bb - y) ** 2
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        n_pos = int(np.sum(yb == 1))
        if n_pos == 0 or n_pos == n:
            skipped += 1
            continue
        da_list.append(_fast_auroc(cand_probs[idx], yb) - _fast_auroc(base_probs[idx], yb))
        db_list.append(float(np.mean(sq_diff[idx])))
        du_list.append(_fast_u2(cand_probs[idx], yb, u2_cov) - _fast_u2(base_probs[idx], yb, u2_cov))

    da = np.asarray(da_list, dtype=np.float64)
    db = np.asarray(db_list, dtype=np.float64)
    du = np.asarray(du_list, dtype=np.float64)
    return {
        "n": int(n),
        "n_boot": int(len(da)),
        "skipped_degenerate": int(skipped),
        "u2_cov": float(u2_cov),
        "delta_auroc": {"point": round(float(pt_da), 6), **_ci_and_p(da)},
        "delta_brier": {"point": round(float(pt_db), 6), **_ci_and_p(db)},
        "delta_u2": {"point": round(float(pt_du), 2), **_ci_and_p(du)},
    }


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_popqa_screen_bootstrap(
    ckpt_dir: Path,
    results_json: Dict[str, Any],
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """Compute exact 10k-resample paired bootstrap on saved PopQA screen_items.jsonl."""
    dv_rows = _read_jsonl(ckpt_dir / "dev_items.jsonl")
    sc_rows = _read_jsonl(ckpt_dir / "screen_items.jsonl")
    dv_y = np.asarray([int(r["orig_correct"]) for r in dv_rows], dtype=np.int64)
    sc_y = np.asarray([int(r["orig_correct"]) for r in sc_rows], dtype=np.int64)

    base_ctrls = results_json["base_controls"]
    nll_cal = _cal_from_dict(base_ctrls["base_sum_nll"]["calibrator"])
    mnll_cal = _cal_from_dict(base_ctrls["base_mean_nll"]["calibrator"])
    fm_cal = _cal_from_dict(base_ctrls["base_first_margin"]["calibrator"])

    baselines: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "base_sum_nll": (
            apply_platt(nll_cal, [-float(r["base_sum_nll"]) for r in sc_rows]),
            apply_platt(nll_cal, [-float(r["base_sum_nll"]) for r in sc_rows]),
        ),
        "base_mean_nll": (
            apply_platt(mnll_cal, [-float(r["base_mean_nll"]) for r in sc_rows]),
            apply_platt(mnll_cal, [-float(r["base_mean_nll"]) for r in sc_rows]),
        ),
        "base_first_margin": (
            apply_platt(fm_cal, [float(r["base_first_margin"]) for r in sc_rows]),
            apply_platt(fm_cal, [float(r["base_first_margin"]) for r in sc_rows]),
        ),
    }

    arm_dev_cals: Dict[str, PlattCalibrator] = {}
    arm_raw_scr: Dict[str, np.ndarray] = {}
    arm_cal_scr: Dict[str, np.ndarray] = {}
    for arm in ALL_ARMS:
        if arm not in sc_rows[0]["arms"]:
            continue
        dv_l = np.asarray([float(r["arms"][arm]["logit_orig"]) for r in dv_rows], dtype=np.float64)
        sc_l = np.asarray([float(r["arms"][arm]["logit_orig"]) for r in sc_rows], dtype=np.float64)
        sc_p = np.asarray([float(r["arms"][arm]["prob_orig"]) for r in sc_rows], dtype=np.float64)
        cal = fit_platt_calibrator(dv_l, dv_y)
        arm_dev_cals[arm] = cal
        arm_raw_scr[arm] = sc_p
        arm_cal_scr[arm] = apply_platt(cal, sc_l)
        if arm != "post_brier_lora":
            baselines[arm] = (sc_p, arm_cal_scr[arm])

    cand_raw = arm_raw_scr["post_brier_lora"]
    cand_cal = arm_cal_scr["post_brier_lora"]
    comparisons: Dict[str, Any] = {}
    for name, (b_raw, b_cal) in baselines.items():
        comparisons[f"post_brier_lora_vs_{name}"] = paired_bootstrap_compare(
            sc_y,
            cand_raw,
            b_raw,
            cand_brier_probs=cand_cal,
            base_brier_probs=b_cal,
            n_boot=n_boot,
            seed=seed,
            u2_cov=0.20,
        )
        comparisons[f"post_brier_lora_vs_{name}"]["delta_brier_raw_cand"] = round(
            float(np.mean((cand_raw - sc_y) ** 2) - np.mean((b_cal - sc_y) ** 2)), 6
        )

    return {
        "n_screen": int(len(sc_y)),
        "pos_rate": round(float(np.mean(sc_y)), 4),
        "dev_platt_cals": {k: _cal_to_dict(v) for k, v in arm_dev_cals.items()},
        "comparisons": comparisons,
    }


def load_triviaqa_ood(max_items: int, seed: int) -> Tuple[List[Item], Dict[str, Any]]:
    """Load non-cold validation items from `mandarjoshi/trivia_qa` `rc.nocontext`."""
    from datasets import load_dataset  # lazy import

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    items: List[Item] = []
    skipped_cold = 0
    skipped_empty = 0

    for idx, row in enumerate(ds):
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
        if _is_cold_text(check_text) or _COLD_WORD_RE.search(check_text):
            skipped_cold += 1
            continue
        prompt = f"{q} Answer with only the short name or entity."
        items.append(
            Item(
                item_id=str(row.get("question_id", f"triviaqa-{idx}")),
                domain="triviaqa_ood",
                person=gold,
                title=q[:80],
                prompt=prompt,
                gold=gold,
                aliases=aliases,
            )
        )

    # Hard cold-domain safety check across the entire filtered pool.
    assert_no_cold_domain_leak(items)

    rng = np.random.default_rng(seed)
    pool_size = len(items)
    if max_items > 0 and len(items) > max_items:
        picked = rng.choice(len(items), size=max_items, replace=False)
        items = [items[int(i)] for i in sorted(picked)]

    meta = {
        "dataset": "mandarjoshi/trivia_qa",
        "config": "rc.nocontext",
        "split": "validation",
        "raw_rows": int(len(ds)),
        "skipped_empty": int(skipped_empty),
        "skipped_cold": int(skipped_cold),
        "clean_pool": int(pool_size),
        "sampled": int(len(items)),
        "seed": int(seed),
    }
    print(
        f"Loaded {len(items)} zero-shot TriviaQA OOD items "
        f"(pool={pool_size}, skipped_cold={skipped_cold}, skipped_empty={skipped_empty}).",
        flush=True,
    )
    return items, meta


def _load_strict_lora_state(model: torch.nn.Module, ckpt_path: Path, device: str) -> int:
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    sd = model.state_dict()
    lora_keys = {k for k in sd if "lora_" in k}
    ckpt_keys = set(state.keys())
    if lora_keys != ckpt_keys:
        missing = sorted(lora_keys - ckpt_keys)[:5]
        extra = sorted(ckpt_keys - lora_keys)[:5]
        raise RuntimeError(f"LoRA state mismatch for {ckpt_path}: missing={missing} extra={extra}")
    for k, v in state.items():
        sd[k].copy_(v.to(device))
    return len(ckpt_keys)


def _fmt_ood_line(label: str, m: Dict[str, Any], cal_m: Dict[str, Any] | None = None, d_pp: float | None = None) -> str:
    cal_s = f" (cal_b={cal_m['brier']:.4f} cal_e={cal_m['ece']:.4f})" if cal_m is not None else ""
    d_s = f" d_acc={d_pp:+.2f}pp" if d_pp is not None else ""
    return (
        f"  [{label}] brier={m['brier']:.4f} auroc={m['auroc']} ece={m['ece']:.4f} "
        f"u2@20={_u2_at(m, 0.20):+.0f} u2@50={_u2_at(m, 0.50):+.0f}{cal_s}{d_s}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 3 v3.1 Paired Bootstrap + Zero-Shot TriviaQA OOD Eval")
    parser.add_argument("--model", required=True)
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ood-items", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--infer-batch-size", type=int, default=64)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy import

    t0 = time.monotonic()
    _set_seed(args.seed)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    res_json = json.loads((ckpt_dir / "results.json").read_text(encoding="utf-8"))
    cfg = res_json["config"]
    use_chat = bool(cfg.get("chat_template", True))
    lora_r = int(cfg.get("lora_r", 16))
    lora_alpha = float(cfg.get("lora_alpha", 32.0))

    print(f"=== PopQA Screen Paired Bootstrap ({args.model}, n_boot={args.n_boot}) ===", flush=True)
    t_b = time.monotonic()
    popqa_boot = run_popqa_screen_bootstrap(ckpt_dir, res_json, n_boot=args.n_boot, seed=args.seed)
    print(f"PopQA bootstrap done in {time.monotonic() - t_b:.1f}s:", flush=True)
    for cname, cobj in popqa_boot["comparisons"].items():
        da = cobj["delta_auroc"]
        db = cobj["delta_brier"]
        du = cobj["delta_u2"]
        print(
            f"  {cname}: dAUROC={da['point']:+.4f} {da['ci95']} p={da['p_two_sided']:.4f} | "
            f"dBrier={db['point']:+.4f} {db['ci95']} p={db['p_two_sided']:.4f} | "
            f"dU2@20={du['point']:+.1f} {du['ci95']} p={du['p_two_sided']:.4f}",
            flush=True,
        )

    dev_platt_cals = {k: _cal_from_dict(v) for k, v in popqa_boot["dev_platt_cals"].items()}

    # Load TriviaQA OOD validation items
    ood_items, ood_meta = load_triviaqa_ood(args.ood_items, seed=args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    yes_id = _single_token_id(tokenizer, "YES")
    no_id = _single_token_id(tokenizer, "NO")

    base_model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    print(f"Loaded {args.model} on {device} ({dtype}) | chat={use_chat} lora=({lora_r},{lora_alpha})", flush=True)

    # Stage 0: Base forced pass + frozen PopQA-fitted calibrators
    s0_t0 = time.monotonic()
    ood_recs = run_forced_pass(
        base_model, tokenizer, ood_items, device, batch_size=args.infer_batch_size, use_chat_template=use_chat
    )
    ood_y = np.asarray([int(r["correct"]) for r in ood_recs], dtype=np.int64)
    base_acc = float(np.mean(ood_y))
    print(
        f"OOD base forced pass done in {time.monotonic() - s0_t0:.1f}s | n={len(ood_y)} "
        f"correct={int(np.sum(ood_y))} base_acc={base_acc:.4f}",
        flush=True,
    )

    ood_rows: List[Dict[str, Any]] = [
        {
            "item_id": r["item_id"],
            "gold": r["gold"],
            "orig_text": r["text"],
            "orig_correct": int(r["correct"]),
            "orig_outcome": r["outcome"],
            "base_sum_nll": round(float(r["sum_nll"]), 6),
            "base_mean_nll": round(float(r["mean_nll"]), 6),
            "base_first_margin": round(float(r["first_margin"]), 6),
            "arms": {},
        }
        for r in ood_recs
    ]

    ood_base_controls: Dict[str, Any] = {}
    ood_ctrl_probs: Dict[str, np.ndarray] = {}
    base_ctrls = res_json["base_controls"]
    for feat, sign, name in (
        ("sum_nll", -1.0, "base_sum_nll"),
        ("mean_nll", -1.0, "base_mean_nll"),
        ("first_margin", 1.0, "base_first_margin"),
    ):
        cal = _cal_from_dict(base_ctrls[name]["calibrator"])
        p = apply_platt(cal, [sign * r[feat] for r in ood_recs])
        ood_ctrl_probs[name] = p
        ood_base_controls[name] = _eval_metrics_cov(p, ood_y, OOD_COVERAGES)
        print(_fmt_ood_line(name, ood_base_controls[name]), flush=True)

    for include_ans, name in ((False, "base_native_pre_yesno"), (True, "base_native_post_yesno")):
        p_raw, l_raw = score_native_probs(
            base_model, tokenizer, ood_recs, yes_id, no_id, include_ans, device,
            batch_size=args.batch_size, return_logits=True, use_chat_template=use_chat,
        )
        cal = _cal_from_dict(base_ctrls[name]["calibrator"])
        p_cal = apply_platt(cal, l_raw)
        lkey = "base_native_post_logit" if include_ans else "base_native_pre_logit"
        for row, lv in zip(ood_rows, l_raw):
            row[lkey] = round(float(lv), 6)
        ood_ctrl_probs[name] = p_cal
        ood_base_controls[name] = {
            "raw": _eval_metrics_cov(p_raw, ood_y, OOD_COVERAGES),
            "popqa_platt": _eval_metrics_cov(p_cal, ood_y, OOD_COVERAGES),
        }
        print(_fmt_ood_line(name, ood_base_controls[name]["popqa_platt"]), flush=True)

    # Stage 1: Evaluate all 4 saved checkpoints zero-shot on TriviaQA OOD
    ood_arms: Dict[str, Any] = {}
    ood_arm_raw: Dict[str, np.ndarray] = {}
    ood_arm_cal: Dict[str, np.ndarray] = {}

    for arm in ALL_ARMS:
        arm_t0 = time.monotonic()
        include_ans = arm != "pre_brier_lora"
        if arm == "post_brier_head_only":
            ckpt_path = ckpt_dir / f"{arm}_head.pt"
            head = PostAnswerHead(int(base_model.config.hidden_size)).to(device)
            sd = torch.load(ckpt_path, map_location=device, weights_only=True)
            head.load_state_dict(sd, strict=True)
            head.eval()
            p_orig, l_orig = score_native_probs(
                base_model, tokenizer, ood_recs, yes_id, no_id, True, device,
                batch_size=args.batch_size, head=head, return_logits=True, use_chat_template=use_chat,
            )
            cal_p = apply_platt(dev_platt_cals[arm], l_orig)
            raw_m = _eval_metrics_cov(p_orig, ood_y, OOD_COVERAGES)
            cal_m = _eval_metrics_cov(cal_p, ood_y, OOD_COVERAGES)
            ood_arms[arm] = {
                "seconds": round(time.monotonic() - arm_t0, 2),
                "raw": raw_m,
                "popqa_dev_platt": cal_m,
                "forced_acc_after": round(base_acc, 4),
                "forced_delta_pp": 0.0,
                "adapted_self": None,
            }
            ood_arm_raw[arm] = p_orig
            ood_arm_cal[arm] = cal_p
            for i, row in enumerate(ood_rows):
                row["arms"][arm] = {
                    "prob_orig": round(float(p_orig[i]), 6),
                    "logit_orig": round(float(l_orig[i]), 6),
                    "adapted_text": ood_recs[i]["text"],
                    "adapted_correct": int(ood_recs[i]["correct"]),
                    "prob_adapted": round(float(p_orig[i]), 6),
                    "logit_adapted": round(float(l_orig[i]), 6),
                }
            print(_fmt_ood_line(f"{arm} ({ood_arms[arm]['seconds']:.1f}s)", raw_m, cal_m, 0.0), flush=True)
            del head
        else:
            ckpt_path = ckpt_dir / f"{arm}_lora.pt"
            inject_lora(base_model, r=lora_r, alpha=lora_alpha)
            n_loaded = _load_strict_lora_state(base_model, ckpt_path, device)
            base_model.eval()
            if hasattr(base_model.config, "use_cache"):
                base_model.config.use_cache = True
            p_orig, l_orig = score_native_probs(
                base_model, tokenizer, ood_recs, yes_id, no_id, include_ans, device,
                batch_size=args.batch_size, return_logits=True, use_chat_template=use_chat,
            )
            after_recs = run_forced_pass(
                base_model, tokenizer, ood_items, device, batch_size=args.infer_batch_size, use_chat_template=use_chat
            )
            y_after = np.asarray([int(r["correct"]) for r in after_recs], dtype=np.int64)
            p_adapt, l_adapt = score_native_probs(
                base_model, tokenizer, after_recs, yes_id, no_id, include_ans, device,
                batch_size=args.batch_size, return_logits=True, use_chat_template=use_chat,
            )
            cal_p = apply_platt(dev_platt_cals[arm], l_orig)
            raw_m = _eval_metrics_cov(p_orig, ood_y, OOD_COVERAGES)
            cal_m = _eval_metrics_cov(cal_p, ood_y, OOD_COVERAGES)
            self_m = _eval_metrics_cov(p_adapt, y_after, OOD_COVERAGES)
            self_cal_m = _eval_metrics_cov(apply_platt(dev_platt_cals[arm], l_adapt), y_after, OOD_COVERAGES)
            acc_after = float(np.mean(y_after))
            d_pp = round(100.0 * (acc_after - base_acc), 2)
            ood_arms[arm] = {
                "seconds": round(time.monotonic() - arm_t0, 2),
                "n_lora_tensors": n_loaded,
                "raw": raw_m,
                "popqa_dev_platt": cal_m,
                "forced_acc_after": round(acc_after, 4),
                "forced_delta_pp": d_pp,
                "adapted_self": self_m,
                "adapted_self_popqa_dev_platt": self_cal_m,
            }
            ood_arm_raw[arm] = p_orig
            ood_arm_cal[arm] = cal_p
            for i, row in enumerate(ood_rows):
                row["arms"][arm] = {
                    "prob_orig": round(float(p_orig[i]), 6),
                    "logit_orig": round(float(l_orig[i]), 6),
                    "adapted_text": after_recs[i]["text"],
                    "adapted_correct": int(after_recs[i]["correct"]),
                    "prob_adapted": round(float(p_adapt[i]), 6),
                    "logit_adapted": round(float(l_adapt[i]), 6),
                }
            print(_fmt_ood_line(f"{arm} ({ood_arms[arm]['seconds']:.1f}s)", raw_m, cal_m, d_pp), flush=True)
            print(
                f"    -> self_ood: brier={self_m['brier']:.4f} auroc={self_m['auroc']} ece={self_m['ece']:.4f} "
                f"u2@20={_u2_at(self_m, 0.20):+.0f} u2@50={_u2_at(self_m, 0.50):+.0f} (cal_b={self_cal_m['brier']:.4f})",
                flush=True,
            )
            unwrap_lora(base_model)
            base_model.eval()
            for p in base_model.parameters():
                p.requires_grad_(False)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Stage 2: Paired bootstrap on TriviaQA OOD (10k resamples)
    print(f"=== TriviaQA OOD Paired Bootstrap (n_boot={args.n_boot}) ===", flush=True)
    ood_baselines: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "base_sum_nll": (ood_ctrl_probs["base_sum_nll"], ood_ctrl_probs["base_sum_nll"]),
        "base_mean_nll": (ood_ctrl_probs["base_mean_nll"], ood_ctrl_probs["base_mean_nll"]),
        "base_first_margin": (ood_ctrl_probs["base_first_margin"], ood_ctrl_probs["base_first_margin"]),
        "pre_brier_lora": (ood_arm_raw["pre_brier_lora"], ood_arm_cal["pre_brier_lora"]),
        "post_brier_head_only": (ood_arm_raw["post_brier_head_only"], ood_arm_cal["post_brier_head_only"]),
        "post_brier_distill_nll": (ood_arm_raw["post_brier_distill_nll"], ood_arm_cal["post_brier_distill_nll"]),
    }
    ood_boot: Dict[str, Any] = {}
    cand_raw = ood_arm_raw["post_brier_lora"]
    cand_cal = ood_arm_cal["post_brier_lora"]
    for name, (b_raw, b_cal) in ood_baselines.items():
        res = paired_bootstrap_compare(
            ood_y,
            cand_raw,
            b_raw,
            cand_brier_probs=cand_cal,
            base_brier_probs=b_cal,
            n_boot=args.n_boot,
            seed=args.seed,
            u2_cov=0.50,
        )
        res["delta_brier_raw_cand"] = round(
            float(np.mean((cand_raw - ood_y) ** 2) - np.mean((b_cal - ood_y) ** 2)), 6
        )
        ood_boot[f"post_brier_lora_vs_{name}"] = res
        da = res["delta_auroc"]
        db = res["delta_brier"]
        du = res["delta_u2"]
        print(
            f"  post_brier_lora_vs_{name}: dAUROC={da['point']:+.4f} {da['ci95']} p={da['p_two_sided']:.4f} | "
            f"dBrier={db['point']:+.4f} {db['ci95']} p={db['p_two_sided']:.4f} | "
            f"dU2@50={du['point']:+.1f} {du['ci95']} p={du['p_two_sided']:.4f}",
            flush=True,
        )

    (out_dir / "ood_items.jsonl").write_text("\n".join(json.dumps(r) for r in ood_rows) + "\n", encoding="utf-8")
    out_obj: Dict[str, Any] = {
        "config": vars(args),
        "source_config": {k: cfg.get(k) for k in ("chat_template", "kl_beta", "lr", "epochs", "lora_r", "lora_alpha", "max_items", "seed")},
        "popqa_screen_bootstrap": popqa_boot,
        "ood_dataset_info": ood_meta,
        "ood_base_acc": round(base_acc, 4),
        "ood_base_controls": ood_base_controls,
        "ood_arms": ood_arms,
        "ood_bootstrap": ood_boot,
        "total_seconds": round(time.monotonic() - t0, 2),
    }
    res_bytes = json.dumps(out_obj, indent=2, sort_keys=True).encode("utf-8")
    res_path = out_dir / "ood_results.json"
    res_path.write_bytes(res_bytes)

    manifest_lines = [
        f"{_sha256_file(p)}  {p.name}"
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (out_dir / "SHA256SUMS").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"TRACK3_OOD_DONE {res_path} sha256={_sha256_bytes(res_bytes)[:16]} seconds={out_obj['total_seconds']}", flush=True)


if __name__ == "__main__":
    main()
