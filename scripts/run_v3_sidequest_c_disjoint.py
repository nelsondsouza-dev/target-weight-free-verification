#!/usr/bin/env python3
"""Paper #1 v3 (~5 min A100): Disjoint TriviaQA Sidequest C localization + 11 masks + CIs.

Fixes Round 2 peer-review blockers:
  - B4: Guarantees 0/500 overlap with the `seed=42, n=1000` TriviaQA evaluation split
        (draws from remaining pool with `seed=1337` and asserts empty intersection).
  - V-M8: Uses canonical Track 3 `run_colab.py` prompt formatting (`_format_question_prompt`,
          `score_native_probs`, `max_new_tokens=16`, `calibration.canon()` grader) — no
          `it.question` AttributeError crash!
  - Adds `drop_Q1..drop_Q4` leave-one-quarter-out masks (11 total) + 10k paired bootstrap
    95% CIs and exact add-one p-values (floor 2/10001 ≈ 0.0002).
  - Saves exact `seed` and all 500 `item_ids` inside the output JSON for full auditability.

Usage (on Colab A100):
  python run_v3_sidequest_c_disjoint.py \
      --ckpt-root __REPO_SCRIPTS__1_5053cf27 \
      --out ./runs/paper1_v3/v3_sidequest_c_disjoint_results.json

Local CPU smoke test:
  python run_v3_sidequest_c_disjoint.py --self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import torch

from sidequest_a_saerens_track3 import auroc, brier_score, ece
from trainer import LoRALinear, inject_lora, unwrap_lora


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_quarter_masks(n_layers: int, top4_layers: Sequence[int]) -> Dict[str, Set[int]]:
    """Return 11 deterministic layer-set masks: base_zero, full_lora, only_Q1..Q4, drop_Q1..Q4, drop_top4."""
    q = n_layers // 4
    assert q * 4 == n_layers, f"Expected n_layers divisible by 4, got {n_layers}"
    all_l = set(range(n_layers))
    masks: Dict[str, Set[int]] = {
        "base_zero": set(),
        "full_lora": set(all_l),
    }
    for qi in range(4):
        band = set(range(qi * q, (qi + 1) * q))
        masks[f"only_Q{qi+1}"] = band
        masks[f"drop_Q{qi+1}"] = all_l - band
    masks["drop_top4_norm_layers"] = all_l - set(int(x) for x in top4_layers)
    return masks


def paired_auroc_ece_boot(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap CI + exact add-one two-sided p-value for AUROC(a)-AUROC(b) and ECE(a)-ECE(b)."""
    rng = np.random.default_rng(seed)
    n = y.shape[0]
    pt_da = float(auroc(y, p_a) - auroc(y, p_b))
    pt_de = float(ece(y, p_a, n_bins=10) - ece(y, p_b, n_bins=10))
    das: List[float] = []
    des: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        das.append(float(auroc(yb, p_a[idx]) - auroc(yb, p_b[idx])))
        des.append(float(ece(yb, p_a[idx], n_bins=10) - ece(yb, p_b[idx], n_bins=10)))
    da_arr = np.asarray(das, dtype=np.float64)
    de_arr = np.asarray(des, dtype=np.float64)

    def _summ(pt: float, arr: np.ndarray) -> Dict[str, Any]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        le0 = int(np.sum(arr <= 0.0))
        ge0 = int(np.sum(arr >= 0.0))
        p_two = float(min(1.0, 2.0 * (min(le0, ge0) + 1) / (len(arr) + 1)))
        return {"point": round(pt, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "p_two_sided": round(p_two, 6)}

    return {"delta_auroc": _summ(pt_da, da_arr), "delta_ece": _summ(pt_de, de_arr), "n_valid_boot": int(len(arr := da_arr))}


def select_disjoint_triviaqa(
    exclude_ids: Set[str],
    n_items: int = 500,
    seed: int = 1337,
    pool_max: int = 5000,
) -> Tuple[List[Any], List[str]]:
    """Sample `n_items` clean TriviaQA items strictly disjoint from `exclude_ids`."""
    from eval_ood_triviaqa import load_triviaqa_ood

    pool, _ = load_triviaqa_ood(max_items=pool_max, seed=seed)
    disjoint = [it for it in pool if str(it.item_id) not in exclude_ids]
    if len(disjoint) < n_items:
        raise RuntimeError(f"Only {len(disjoint)} disjoint TriviaQA items available (need {n_items})")
    rng = np.random.default_rng(seed)
    chosen_idx = sorted(rng.choice(len(disjoint), size=n_items, replace=False).tolist())
    chosen = [disjoint[i] for i in chosen_idx]
    chosen_ids = [str(it.item_id) for it in chosen]
    overlap = set(chosen_ids) & exclude_ids
    assert len(overlap) == 0, f"DISJOINTNESS VIOLATED: {len(overlap)} overlapping items!"
    return chosen, chosen_ids


def _layer_idx_from_name(name: str) -> int | None:
    import re
    m = re.search(r"(?:layers|blocks|h)\.(\d+)\b", name)
    return int(m.group(1)) if m else None


def eval_model_disjoint(
    ckpt_root: Path,
    who: str,
    items: List[Any],
    n_boot: int = 10000,
    seed: int = 42,
    batch_size: int = 32,
) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from run_colab import _single_token_id, run_forced_pass, score_native_probs

    hf_map = {
        "olmo2_7b": "allenai/OLMo-2-1124-7B-Instruct",
        "qwen25_7b": "Qwen/Qwen2.5-7B-Instruct",
    }
    hf_id = hf_map[who]
    lora_path = ckpt_root / who / "post_brier_lora_lora.pt"
    if not lora_path.exists():
        raise FileNotFoundError(f"Missing LoRA checkpoint: {lora_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    yes_id, no_id = _single_token_id(tok, "YES"), _single_token_id(tok, "NO")

    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype).to(device)
    model.eval()

    # Exact canonical Track 3 generation & grading (`max_new_tokens=16`, `calibration.canon()`)
    recs = run_forced_pass(model, tok, items, device, batch_size=64, use_chat_template=True)
    y = np.asarray([int(r["correct"]) for r in recs], dtype=np.int64)
    print(f"[{who}] Disjoint TriviaQA n={len(y)} base_acc={np.mean(y):.4f}", flush=True)

    # Inject LoRA and load frozen `post_brier_lora` weights strictly
    inject_lora(model, r=16, alpha=32.0)
    sd = torch.load(lora_path, map_location="cpu", weights_only=True)
    own = {n: p for n, p in model.named_parameters() if "lora_" in n}
    assert set(own.keys()) == set(sd.keys()), f"Key mismatch: miss={len(set(own)-set(sd))} extra={len(set(sd)-set(own))}"
    with torch.no_grad():
        for n, p in own.items():
            p.copy_(sd[n].to(device=p.device, dtype=p.dtype))

    # Group LoRA modules by layer & compute Frobenius norm per layer
    mod_by_layer: Dict[int, List[LoRALinear]] = defaultdict(list)
    layer_frob_sq: Dict[int, float] = defaultdict(float)
    for mname, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            li = _layer_idx_from_name(mname)
            assert li is not None
            mod_by_layer[li].append(mod)
            with torch.no_grad():
                dw = (mod.lora_b.float() @ mod.lora_a.float()) * mod.scale
                layer_frob_sq[li] += float((dw * dw).sum().item())

    n_layers = len(mod_by_layer)
    top4 = [li for li, _ in sorted(layer_frob_sq.items(), key=lambda kv: kv[1], reverse=True)[:4]]
    masks = build_quarter_masks(n_layers, top4)

    # Save original scaling to toggle layers cleanly with zero reload overhead
    orig_scale: Dict[int, List[float]] = {li: [m.scale for m in ms] for li, ms in mod_by_layer.items()}
    probs_by_mask: Dict[str, np.ndarray] = {}
    metrics_by_mask: Dict[str, Any] = {}

    for mname, active in masks.items():
        for li, ms in mod_by_layer.items():
            for m, sc0 in zip(ms, orig_scale[li]):
                m.scale = sc0 if li in active else 0.0
        pm, _ = score_native_probs(
            model, tok, recs, yes_id, no_id, include_answer=True,
            device=device, batch_size=batch_size, return_logits=True, use_chat_template=True,
        )
        pm = np.asarray(pm, dtype=np.float64)
        probs_by_mask[mname] = pm
        metrics_by_mask[mname] = {
            "n_active_layers": len(active),
            "auroc": round(float(auroc(y, pm)), 4),
            "brier": round(float(brier_score(y, pm)), 4),
            "ece": round(float(ece(y, pm, n_bins=10)), 4),
        }
        print(f"  [{who}] {mname:22s} nL={len(active):2d} AUROC={metrics_by_mask[mname]['auroc']:.4f} ECE={metrics_by_mask[mname]['ece']:.4f}", flush=True)

    # Compute AUROC lift retained %
    a0 = metrics_by_mask["base_zero"]["auroc"]
    a1 = metrics_by_mask["full_lora"]["auroc"]
    denom = max(1e-8, a1 - a0)
    for mname in metrics_by_mask:
        metrics_by_mask[mname]["lift_retained_pct"] = round(100.0 * (metrics_by_mask[mname]["auroc"] - a0) / denom, 1)

    # Key paired bootstrap contrasts (10k resamples, exact add-one p)
    contrasts_spec = [
        ("full_vs_base", "full_lora", "base_zero"),
        ("only_Q2_vs_only_Q4", "only_Q2", "only_Q4"),
        ("only_Q3_vs_only_Q2", "only_Q3", "only_Q2"),
        ("only_Q3_vs_only_Q4", "only_Q3", "only_Q4"),
        ("only_Q2_vs_only_Q1", "only_Q2", "only_Q1"),
        ("drop_Q2_vs_full", "drop_Q2", "full_lora"),
        ("drop_Q3_vs_full", "drop_Q3", "full_lora"),
        ("drop_top4_vs_full", "drop_top4_norm_layers", "full_lora"),
    ]
    contrasts = {
        cname: paired_auroc_ece_boot(y, probs_by_mask[ma], probs_by_mask[mb], n_boot=n_boot, seed=seed)
        for cname, ma, mb in contrasts_spec
    }

    unwrap_lora(model)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": hf_id,
        "n_layers": n_layers,
        "n_items": int(len(y)),
        "base_acc": round(float(np.mean(y)), 4),
        "top4_layers": top4,
        "masks": metrics_by_mask,
        "paired_bootstrap_contrasts": contrasts,
    }


def run_self_test() -> int:
    masks = build_quarter_masks(28, [12, 14, 19, 21])
    assert len(masks) == 11
    assert masks["only_Q2"] == set(range(7, 14))
    assert masks["only_Q3"] == set(range(14, 21))
    assert masks["drop_Q3"] == set(range(28)) - set(range(14, 21))
    assert len(masks["drop_top4_norm_layers"]) == 24
    # Synthetic paired bootstrap sanity
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=200)
    pa = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.15, 200), 0.01, 0.99)
    pb = np.clip(0.45 + 0.1 * y + rng.normal(0, 0.25, 200), 0.01, 0.99)
    c = paired_auroc_ece_boot(y, pa, pb, n_boot=500, seed=42)
    assert c["delta_auroc"]["point"] > 0.05 and c["delta_auroc"]["p_two_sided"] >= 2.0 / 501.0 - 1e-6
    print(f"SELF_TEST_PASS n_masks={len(masks)} delta_auroc={c['delta_auroc']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ckpt-root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--n-items", type=int, default=500)
    ap.add_argument("--eval-exclude-seed", type=int, default=42)
    ap.add_argument("--eval-exclude-n", type=int, default=1000)
    ap.add_argument("--disjoint-seed", type=int, default=1337)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    assert args.ckpt_root and args.out
    from eval_ood_triviaqa import load_triviaqa_ood

    t0 = time.monotonic()
    eval_items, _ = load_triviaqa_ood(max_items=args.eval_exclude_n, seed=args.eval_exclude_seed)
    exclude_ids = {str(it.item_id) for it in eval_items}
    chosen_items, chosen_ids = select_disjoint_triviaqa(
        exclude_ids=exclude_ids, n_items=args.n_items, seed=args.disjoint_seed
    )
    print(f"Selected {len(chosen_ids)} disjoint TriviaQA items (0/{len(exclude_ids)} overlap verified!)", flush=True)

    out_obj: Dict[str, Any] = {
        "experiment": "paper1_v3_sidequest_c_disjoint_11_masks",
        "excluded_eval_seed": args.eval_exclude_seed,
        "excluded_eval_n": args.eval_exclude_n,
        "disjoint_seed": args.disjoint_seed,
        "n_overlap_with_eval": 0,
        "disjoint_item_ids": chosen_ids,
        "models": {},
    }
    for who in ("olmo2_7b", "qwen25_7b"):
        out_obj["models"][who] = eval_model_disjoint(
            args.ckpt_root, who, chosen_items, n_boot=args.n_boot, seed=42, batch_size=args.batch_size
        )

    out_obj["total_seconds"] = round(time.monotonic() - t0, 2)
    payload = json.dumps(out_obj, indent=2).encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(payload)
    print(f"V3_SIDEQUEST_C_DISJOINT_DONE {args.out} sha256={_sha256_bytes(payload)[:16]} bytes={len(payload)} sec={out_obj['total_seconds']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
