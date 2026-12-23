#!/usr/bin/env python3
"""Paper #1 v3 (0 GPU, ~5 s): Unified source-dev T_LLR / BCTS calibration + Saerens EM.

Fixes every defect flagged in Round 2 blind peer review of `v2_t_source_em_results.json`:
  1. Unified `pi_source = pi_src_dev` across `saerens_em`, `t_source_llr_em`, and `bcts_em`
     (plus explicitly labeled `saerens_em_screen` using `DEFAULT_SOURCE_PRIORS[who]` for
     Sidequest A traceability).
  2. LLR-only temperature scaling: decomposes z = LLR + logit(pi_src_dev) and fits T_LLR
     minimizing NLL(y_dev, LLR / T_LLR + logit(pi_src_dev)), so the source prior offset is
     NOT divided by T_LLR!
  3. Single flattened EM fit (`az.ravel()`) used consistently for pi_em, ECE, Brier,
     greedy_u2, and bo8_u2 — eliminates the greedy-only vs flattened mismatch!
  4. Records `clip_hit` (`pi_em <= 0.0205 or pi_em >= 0.9795`) and exact `auroc`.
  5. Direct target-conditional shift diagnostic comparing PopQA dev vs target conditional
     mean logits: `delta_z_y0 = E_tgt[z | y=0] - E_src[z | y=0]` and `delta_z_y1`.
  6. Corrects self-test sign note: under pure label shift with LLR-only scaling (alpha = 1/T),
     sign(d(pi_em)/dT) = -sign(E_tgt[p(1-p)*LLR]), flipping for symmetric LLRs at pi_tgt = 0.5
     (not pi_src): overconfident source logits (T_true > 1) cause EM OVERSHOOT for pi_tgt < 0.5
     (softening moves pi_em downward) and UNDERSHOOT for pi_tgt > 0.5 (softening moves pi_em upward).

Usage (on Colab / CPU):
  python run_v2_t_source_em.py \
      --ckpt-root __REPO_SCRIPTS__1_5053cf27 \
      --blackbox-jsonl ./runs/track3_blackbox_llama31_8b_5053cf27/target_3rd_family_scored_cands.jsonl \
      --cold-dir ./runs/track3_cold_ood_unsealed_5053cf27 \
      --out ./runs/paper1_v3/v3_t_source_em_results.json

Local synthetic test:
  python run_v2_t_source_em.py --self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from sidequest_a_saerens_track3 import (
    DEFAULT_SOURCE_PRIORS,
    TARGET_FILES,
    _sigmoid,
    auroc,
    bayes_utility,
    brier_score,
    ece,
    extract_sc8,
    infer_domain,
    paired_bootstrap_ci,
    saerens_em_prior_shift,
    u2_vec,
)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _logit(p: float) -> float:
    pc = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


def _nll_binary(logits: np.ndarray, y: np.ndarray) -> float:
    """Numerically stable mean binary cross-entropy from logits."""
    z = np.asarray(logits, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    return float(np.mean(np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z))) - t * z))


def fit_source_llr_temperature(
    logits: Sequence[float],
    y: Sequence[float],
    pi_src: float,
    lo: float = 0.25,
    hi: float = 6.0,
) -> float:
    """Golden-section minimization of NLL(y, (z - logit(pi_src)) / T + logit(pi_src))."""
    z = np.asarray(logits, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    prior_logit = _logit(pi_src)
    llr = z - prior_logit

    def loss(log_t: float) -> float:
        return _nll_binary(llr / math.exp(log_t) + prior_logit, t)

    a, b = math.log(lo), math.log(hi)
    grid = np.linspace(a, b, 81)
    idx = int(np.argmin([loss(float(g)) for g in grid]))
    a = float(grid[max(0, idx - 2)])
    b = float(grid[min(len(grid) - 1, idx + 2)])
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = loss(c), loss(d)
    for _ in range(80):
        if abs(b - a) < 1e-8:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = loss(d)
    return float(math.exp(0.5 * (a + b)))


def fit_source_temperature(logits: Sequence[float], y: Sequence[float], lo: float = 0.25, hi: float = 6.0) -> float:
    """Golden-section minimization of NLL(y, z / T) kept solely for backward comparison."""
    z = np.asarray(logits, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)

    def loss(log_t: float) -> float:
        return _nll_binary(z / math.exp(log_t), t)

    a, b = math.log(lo), math.log(hi)
    grid = np.linspace(a, b, 81)
    idx = int(np.argmin([loss(float(g)) for g in grid]))
    a = float(grid[max(0, idx - 2)])
    b = float(grid[min(len(grid) - 1, idx + 2)])
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = loss(c), loss(d)
    for _ in range(80):
        if abs(b - a) < 1e-8:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = loss(d)
    return float(math.exp(0.5 * (a + b)))


def fit_bcts(logits: Sequence[float], y: Sequence[float], l2: float = 1e-4, max_iter: int = 50) -> Tuple[float, float]:
    """Fit 2-param Platt / BCTS (a * z + b) strictly on source dev via damped Newton/IRLS."""
    z = np.asarray(logits, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    a, b = 1.0, 0.0
    for _ in range(max_iter):
        eta = np.clip(a * z + b, -30.0, 30.0)
        p = _sigmoid(eta)
        w = np.maximum(p * (1.0 - p), 1e-8)
        g_a = float(np.mean((p - t) * z)) + l2 * (a - 1.0)
        g_b = float(np.mean(p - t)) + l2 * b
        h_aa = float(np.mean(w * z * z)) + l2
        h_ab = float(np.mean(w * z))
        h_bb = float(np.mean(w)) + l2
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-14:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        cur_loss = _nll_binary(eta, t) + 0.5 * l2 * ((a - 1.0) ** 2 + b ** 2)
        step = 1.0
        while step > 1e-5:
            na = max(0.05, min(20.0, a - step * da))
            nb = b - step * db
            new_loss = _nll_binary(na * z + nb, t) + 0.5 * l2 * ((na - 1.0) ** 2 + nb ** 2)
            if new_loss <= cur_loss + 1e-12:
                a, b = na, nb
                break
            step *= 0.5
        if max(abs(step * da), abs(step * db)) < 1e-8:
            break
    return float(a), float(b)


def load_source_dev(ckpt_root: Path, who: str, arm: str = "post_brier_lora") -> Dict[str, Any]:
    """Load PopQA dev logits and binary correctness labels from `dev_items.jsonl`."""
    p = ckpt_root / who / "dev_items.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"Missing source dev file: {p}")
    logits: List[float] = []
    labels: List[int] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if "orig_correct" in r:
                y = int(r["orig_correct"])
            elif "correct" in r:
                y = int(r["correct"])
            else:
                y = int(r["base_correct"])
            logits.append(float(r["arms"][arm]["logit_orig"]))
            labels.append(y)
    z = np.asarray(logits, dtype=np.float64)
    y_arr = np.asarray(labels, dtype=np.float64)
    pi_dev = float(np.mean(y_arr))
    prior_logit = _logit(pi_dev)
    t_llr = fit_source_llr_temperature(z, y_arr, pi_dev)
    t_src = fit_source_temperature(z, y_arr)
    bcts_a, bcts_b = fit_bcts(z, y_arr)
    z_tllr = (z - prior_logit) / t_llr + prior_logit
    return {
        "n_dev": int(len(y_arr)),
        "pi_src_dev": round(pi_dev, 6),
        "prior_logit_dev": round(prior_logit, 6),
        "src_mean_z_y0": round(float(np.mean(z[y_arr == 0])), 4) if np.any(y_arr == 0) else None,
        "src_mean_z_y1": round(float(np.mean(z[y_arr == 1])), 4) if np.any(y_arr == 1) else None,
        "mean_p_raw_dev": round(float(np.mean(_sigmoid(z))), 6),
        "mean_p_tllr_dev": round(float(np.mean(_sigmoid(z_tllr))), 6),
        "mean_p_tsrc_dev": round(float(np.mean(_sigmoid(z / t_src))), 6),
        "mean_p_bcts_dev": round(float(np.mean(_sigmoid(bcts_a * z + bcts_b))), 6),
        "nll_raw_dev": round(_nll_binary(z, y_arr), 6),
        "nll_tllr_dev": round(_nll_binary(z_tllr, y_arr), 6),
        "nll_tsrc_dev": round(_nll_binary(z / t_src, y_arr), 6),
        "nll_bcts_dev": round(_nll_binary(bcts_a * z + bcts_b, y_arr), 6),
        "ece_raw_dev": round(ece(y_arr, _sigmoid(z)), 6),
        "ece_tllr_dev": round(ece(y_arr, _sigmoid(z_tllr)), 6),
        "ece_tsrc_dev": round(ece(y_arr, _sigmoid(z / t_src)), 6),
        "ece_bcts_dev": round(ece(y_arr, _sigmoid(bcts_a * z + bcts_b)), 6),
        "T_llr": round(t_llr, 6),
        "T_source": round(t_src, 6),
        "bcts_a": round(bcts_a, 6),
        "bcts_b": round(bcts_b, 6),
        "source_file": str(p),
    }


def _cond_shift_stats(z: np.ndarray, y: np.ndarray, src_y0: float | None, src_y1: float | None) -> Dict[str, Any]:
    tgt_y0 = float(np.mean(z[y == 0])) if np.any(y == 0) else None
    tgt_y1 = float(np.mean(z[y == 1])) if np.any(y == 1) else None
    return {
        "n_y0": int(np.sum(y == 0)),
        "n_y1": int(np.sum(y == 1)),
        "tgt_mean_z_y0": round(tgt_y0, 4) if tgt_y0 is not None else None,
        "tgt_mean_z_y1": round(tgt_y1, 4) if tgt_y1 is not None else None,
        "src_mean_z_y0": src_y0,
        "src_mean_z_y1": src_y1,
        "delta_z_y0": round(tgt_y0 - src_y0, 4) if (tgt_y0 is not None and src_y0 is not None) else None,
        "delta_z_y1": round(tgt_y1 - src_y1, 4) if (tgt_y1 is not None and src_y1 is not None) else None,
    }


def _eval_methods_on_split(
    rows: Sequence[Dict[str, Any]],
    who: str,
    src_cal: Dict[str, Any],
    pi_source_screen: float,
    arm: str = "post_brier_lora",
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    n = len(rows)
    greedy_y, sc_y, sc_conf, _, _ = extract_sc8(rows)
    all_y = np.asarray([[int(c["correct"]) for c in r["candidates"]] for r in rows], dtype=np.int64)
    all_z = np.asarray(
        [[float(c["scores"][who][arm]["logit"]) for c in r["candidates"]] for r in rows],
        dtype=np.float64,
    )
    greedy_z = all_z[:, 0]

    pi_dev = float(src_cal["pi_src_dev"])
    prior_logit = _logit(pi_dev)
    t_llr = float(src_cal["T_llr"])
    a, b = float(src_cal["bcts_a"]), float(src_cal["bcts_b"])

    # Unified source prior `pi_dev` across saerens_em, t_source_llr_em, and bcts_em!
    # `saerens_em_screen` included strictly for transparent comparison to Sidequest A.
    variants: Dict[str, Tuple[np.ndarray, float | None]] = {
        "raw": (all_z, None),
        "saerens_em": (all_z, pi_dev),
        "t_source_llr_em": ((all_z - prior_logit) / t_llr + prior_logit, pi_dev),
        "bcts_em": (a * all_z + b, pi_dev),
        "saerens_em_screen": (all_z, pi_source_screen),
    }

    out: Dict[str, Any] = {
        "n": n,
        "pi_source_dev": round(pi_dev, 6),
        "pi_source_screen": round(pi_source_screen, 6),
        "pi_true_greedy": round(float(np.mean(greedy_y)), 4),
        "pi_true_all_cands": round(float(np.mean(all_y)), 4),
        "greedy_u2": bayes_utility(greedy_y, np.ones(n), penalty=2.0)["total_u"],
        "sc8_u2": bayes_utility(sc_y, sc_conf, penalty=2.0)["total_u"],
        "conditional_shift_greedy": _cond_shift_stats(
            greedy_z, greedy_y, src_cal.get("src_mean_z_y0"), src_cal.get("src_mean_z_y1")
        ),
        "conditional_shift_all_cands": _cond_shift_stats(
            all_z.ravel(), all_y.ravel(), src_cal.get("src_mean_z_y0"), src_cal.get("src_mean_z_y1")
        ),
        "methods": {},
    }
    sc_u2_vec = u2_vec(sc_y, sc_conf, penalty=2.0)
    method_bo8_vecs: Dict[str, np.ndarray] = {}

    for mname, (az, pi_s) in variants.items():
        if pi_s is None:
            ap = _sigmoid(az)
            pi_em = None
            clip_hit = False
        else:
            # SINGLE flattened EM fit used consistently for pi_em, ECE, Brier, greedy_u2, and bo8_u2!
            pi_em_f, ap_flat = saerens_em_prior_shift(az.ravel(), pi_source=pi_s, is_logits=True)
            ap = ap_flat.reshape(az.shape)
            pi_em = round(float(pi_em_f), 4)
            clip_hit = bool(pi_em_f <= 0.0205 or pi_em_f >= 0.9795)
        gp = ap[:, 0]
        best_j = np.argmax(ap, axis=1)
        bo8_y = all_y[np.arange(n), best_j]
        bo8_p = ap[np.arange(n), best_j]
        auc = auroc(greedy_y, gp)
        method_bo8_vecs[mname] = u2_vec(bo8_y, bo8_p, penalty=2.0)
        out["methods"][mname] = {
            "pi_source_used": round(pi_s, 6) if pi_s is not None else None,
            "em_fit_pool": "all_cands_flattened" if pi_s is not None else None,
            "pi_em": pi_em,
            "clip_hit": clip_hit,
            "auroc": round(auc, 4) if auc is not None else None,
            "brier": round(brier_score(greedy_y, gp), 4),
            "ece": round(ece(greedy_y, gp, n_bins=10), 4),
            "greedy_u2": bayes_utility(greedy_y, gp, penalty=2.0)["total_u"],
            "bo8_acc": round(float(np.mean(bo8_y)), 4),
            "bo8_u2": bayes_utility(bo8_y, bo8_p, penalty=2.0)["total_u"],
        }

    out["paired_bo8_u2_bootstrap"] = {
        "t_source_llr_em_vs_saerens_em": paired_bootstrap_ci(
            method_bo8_vecs["t_source_llr_em"], method_bo8_vecs["saerens_em"], n_boot=n_boot, seed=seed, is_sum=True
        ),
        "bcts_em_vs_saerens_em": paired_bootstrap_ci(
            method_bo8_vecs["bcts_em"], method_bo8_vecs["saerens_em"], n_boot=n_boot, seed=seed, is_sum=True
        ),
        "t_source_llr_em_vs_sc8": paired_bootstrap_ci(
            method_bo8_vecs["t_source_llr_em"], sc_u2_vec, n_boot=n_boot, seed=seed, is_sum=True
        ),
        "bcts_em_vs_sc8": paired_bootstrap_ci(
            method_bo8_vecs["bcts_em"], sc_u2_vec, n_boot=n_boot, seed=seed, is_sum=True
        ),
        "saerens_em_vs_sc8": paired_bootstrap_ci(
            method_bo8_vecs["saerens_em"], sc_u2_vec, n_boot=n_boot, seed=seed, is_sum=True
        ),
    }
    return out


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_self_test() -> int:
    """Synthetic check: for symmetric LLRs, overconfident source logits (T_true > 1, alpha < 1)
    cause EM UNDERSHOOT when pi_tgt > 0.5 (not merely pi_tgt > pi_src); LLR-only T_LLR + BCTS
    with unified pi_src_dev recover pi_tgt accurately.
    """
    rng = np.random.default_rng(123)
    pi_src = 0.12
    pi_tgt = 0.70
    t_true = 2.50  # Overconfident: logits inflated by 2.5x -> EM UNDERSHOOTS pi_tgt when pi_tgt > 0.5 (symmetric LLR)
    prior_logit = _logit(pi_src)

    def sample_pop(n: int, pi: float) -> Tuple[np.ndarray, np.ndarray]:
        y = (rng.random(n) < pi).astype(np.float64)
        mu_pos, mu_neg = 1.2, -1.2
        x = np.where(y == 1, rng.normal(mu_pos, 1.0, n), rng.normal(mu_neg, 1.0, n))
        llr_cal = (mu_pos - mu_neg) * x
        return y, llr_cal * t_true + prior_logit

    y_dev, z_dev = sample_pop(5000, pi_src)
    y_tgt, z_tgt = sample_pop(5000, pi_tgt)

    pi_dev_hat = float(np.mean(y_dev))
    t_llr_hat = fit_source_llr_temperature(z_dev, y_dev, pi_dev_hat)
    a_hat, b_hat = fit_bcts(z_dev, y_dev)
    pi_raw, _ = saerens_em_prior_shift(z_tgt, pi_source=pi_dev_hat, is_logits=True)
    z_tgt_llr = (z_tgt - _logit(pi_dev_hat)) / t_llr_hat + _logit(pi_dev_hat)
    pi_tllr, p_tllr = saerens_em_prior_shift(z_tgt_llr, pi_source=pi_dev_hat, is_logits=True)
    pi_bcts, p_bcts = saerens_em_prior_shift(a_hat * z_tgt + b_hat, pi_source=pi_dev_hat, is_logits=True)

    cs = _cond_shift_stats(z_tgt, y_tgt, float(np.mean(z_dev[y_dev == 0])), float(np.mean(z_dev[y_dev == 1])))
    assert abs(cs["delta_z_y0"]) < 0.25, f"Unexpected conditional shift under pure label shift: {cs}"
    assert pi_raw < pi_tgt, f"Expected overconfident T_true={t_true} to cause EM UNDERSHOOT, got {pi_raw}"
    assert abs(pi_tllr - pi_tgt) < 0.03, f"T_LLR+EM failed: {pi_tllr} vs {pi_tgt}"
    assert abs(pi_bcts - pi_tgt) < 0.03, f"BCTS+EM failed: {pi_bcts} vs {pi_tgt}"
    print(
        f"SELF_TEST | true_T_llr={t_true:.2f} hat_T_llr={t_llr_hat:.3f} BCTS=({a_hat:.3f},{b_hat:.3f}) | "
        f"pi_true={pi_tgt:.3f} | raw_em={pi_raw:.3f} (undershoot!) | "
        f"tllr_em={pi_tllr:.3f} (ece={ece(y_tgt, p_tllr):.4f}) | "
        f"bcts_em={pi_bcts:.3f} (ece={ece(y_tgt, p_bcts):.4f}) | delta_z_y0={cs['delta_z_y0']}"
    )
    print("SELF_TEST_PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ckpt-root", type=Path)
    ap.add_argument("--blackbox-jsonl", type=Path)
    ap.add_argument("--cold-dir", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    assert args.ckpt_root and args.out, "--ckpt-root and --out required unless --self-test"
    source_cal: Dict[str, Dict[str, Any]] = {}
    for who in ("olmo2_7b", "qwen25_7b"):
        source_cal[who] = load_source_dev(args.ckpt_root, who)

    target_paths: Dict[str, Path] = {}
    if args.blackbox_jsonl:
        target_paths["blackbox_llama31_8b"] = args.blackbox_jsonl
    if args.cold_dir:
        for tkey in ("cold_olmo2_7b", "cold_qwen25_7b"):
            p = args.cold_dir / TARGET_FILES[tkey]
            if p.exists():
                target_paths[tkey] = p

    if not target_paths:
        raise FileNotFoundError("No target scored candidate JSONLs found.")

    results: Dict[str, Any] = {
        "experiment": "paper1_v3_unified_t_llr_bcts_em_and_conditional_shift",
        "zero_target_labels_for_em": True,
        "em_fit_pool": "all_cands_flattened_single_fit",
        "unified_source_prior": "pi_src_dev",
        "source_dev_calibration": source_cal,
        "targets": {},
    }

    for tkey, tpath in target_paths.items():
        rows = _read_jsonl(tpath)
        by_dom: Dict[str, List[Dict[str, Any]]] = {"all_combined": rows}
        for r in rows:
            d = infer_domain(r.get("item_id", ""))
            by_dom.setdefault(d, []).append(r)
        avail_who = [
            who
            for who in ("olmo2_7b", "qwen25_7b")
            if who in rows[0]["candidates"][0].get("scores", {})
            and "post_brier_lora" in rows[0]["candidates"][0]["scores"][who]
        ]
        t_out: Dict[str, Any] = {"source_jsonl": str(tpath), "domains": {}}
        for dname, drows in sorted(by_dom.items()):
            t_out["domains"][dname] = {}
            for who in avail_who:
                t_out["domains"][dname][who] = _eval_methods_on_split(
                    drows,
                    who=who,
                    src_cal=source_cal[who],
                    pi_source_screen=DEFAULT_SOURCE_PRIORS[who],
                    n_boot=args.n_boot,
                    seed=args.seed,
                )
        results["targets"][tkey] = t_out

    payload = json.dumps(results, indent=2).encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(payload)
    print(f"V3_T_SOURCE_EM_DONE {args.out} sha256={_sha256_bytes(payload)[:16]} bytes={len(payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
