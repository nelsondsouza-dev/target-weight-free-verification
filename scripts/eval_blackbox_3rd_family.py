"""Track 3 v3.4: TRUE Weight-Free Black-Box Unseen 3rd-Family Verifier Test.

Answers Nelson's exact original question:
  "Can frozen external verifiers (OLMo-2-7B and Qwen2.5-7B `post_brier_lora`,
   trained ONLY on non-cold PopQA) detect and correct mistakes of a COMPLETELY
   UNSEEN 3rd model family (`NousResearch/Meta-Llama-3.1-8B-Instruct`) using
   TEXT OUTPUTS ONLY (zero target weights, zero target logprobs, zero target
   retraining, zero threshold tuning)?"

Datasets (strictly frozen, zero tuning):
  1. `triviaqa_val` (1,000 non-cold validation items, seed=42)
  2. `national_capitals` (195 UN member+observer states — unsealed by Nelson 2026-12-22)
  3. `chemical_elements` (118 IUPAC elements Z=1..118 — unsealed by Nelson 2026-12-22)

Target's own white-box `sum_nll` / `mean_nll` is reported strictly as a
WHITE-BOX REFERENCE CEILING (never passed to either external verifier!).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from calibration import (
    Item,
    apply_platt,
    brier_score,
    ece,
    fit_platt_calibrator,
    matched_coverage_curve,
)
from eval_cold_ood import _add_mc_p, build_cold_items
from eval_correction_v31 import (
    OOD_MODELS,
    _dedup_candidates,
    _free_cuda,
    _generate_pool,
    _paired_raw_brier_ece_bootstrap,
    _save_cands_jsonl,
    _score_unique_with_verifier_model,
    _select_majority_vote,
    _attach_scores,
    paired_acc_bootstrap,
)
from eval_ood_triviaqa import _fast_auroc, load_triviaqa_ood, paired_bootstrap_compare
from run_colab import (
    _set_seed,
    _sha256_bytes,
    _sha256_file,
    _single_token_id,
    _u2_at,
)
from run_rsi_v32 import TAU_U1, TAU_U2, _bayes_utility_vec, _paired_sum_bootstrap

DEFAULT_TARGET = "NousResearch/Meta-Llama-3.1-8B-Instruct"


def _eval_blackbox_slice(
    cands_slice: Sequence[List[Dict[str, Any]]],
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    n = len(cands_slice)
    greedy_cands = [cs[0] for cs in cands_slice]
    g_y = np.asarray([int(c["correct"]) for c in greedy_cands], dtype=np.int64)
    both = 0 < int(np.sum(g_y == 1)) < n

    # Blind external verifier probabilities (TEXT ONLY — zero target weights/logprobs!)
    probs: Dict[str, np.ndarray] = {
        "olmo_base_yesno": np.asarray([float(c["scores"]["olmo2_7b"]["base_native_post_yesno"]["prob"]) for c in greedy_cands], dtype=np.float64),
        "olmo_distill_nll": np.asarray([float(c["scores"]["olmo2_7b"]["post_brier_distill_nll"]["prob"]) for c in greedy_cands], dtype=np.float64),
        "olmo_post_brier_lora": np.asarray([float(c["scores"]["olmo2_7b"]["post_brier_lora"]["prob"]) for c in greedy_cands], dtype=np.float64),
        "qwen_base_yesno": np.asarray([float(c["scores"]["qwen25_7b"]["base_native_post_yesno"]["prob"]) for c in greedy_cands], dtype=np.float64),
        "qwen_distill_nll": np.asarray([float(c["scores"]["qwen25_7b"]["post_brier_distill_nll"]["prob"]) for c in greedy_cands], dtype=np.float64),
        "qwen_post_brier_lora": np.asarray([float(c["scores"]["qwen25_7b"]["post_brier_lora"]["prob"]) for c in greedy_cands], dtype=np.float64),
    }
    probs["ext_ensemble_lora"] = 0.5 * probs["olmo_post_brier_lora"] + 0.5 * probs["qwen_post_brier_lora"]
    probs["ext_ensemble_base"] = 0.5 * probs["olmo_base_yesno"] + 0.5 * probs["qwen_base_yesno"]

    # White-box reference ceiling (NOT available to external verifiers; raw -sum_nll for ranking!)
    wb_neg_sum = np.asarray([-float(c["sum_nll"]) for c in greedy_cands], dtype=np.float64)
    wb_neg_mean = np.asarray([-float(c["mean_nll"]) for c in greedy_cands], dtype=np.float64)

    det: Dict[str, Any] = {}
    for k, p in probs.items():
        c = matched_coverage_curve(p, g_y, coverages=(0.20, 0.50, 0.70))
        det[k] = {
            "auroc": round(_fast_auroc(p, g_y), 6) if both else None,
            "brier": round(brier_score(p, g_y), 6),
            "ece": round(ece(p, g_y, n_bins=10), 6),
            "u2_50": round(_u2_at({"curve": c}, 0.50), 1),
        }
    if both:
        wb_c = matched_coverage_curve(wb_neg_sum, g_y, coverages=(0.20, 0.50, 0.70))
        wb_mc = matched_coverage_curve(wb_neg_mean, g_y, coverages=(0.20, 0.50, 0.70))
        det["target_sum_nll_whitebox_ref"] = {
            "auroc": round(_fast_auroc(wb_neg_sum, g_y), 6),
            "u2_50": round(_u2_at({"curve": wb_c}, 0.50), 1),
        }
        det["target_mean_nll_whitebox_ref"] = {
            "auroc": round(_fast_auroc(wb_neg_mean, g_y), 6),
            "u2_50": round(_u2_at({"curve": wb_mc}, 0.50), 1),
        }

    # Bootstrap blind verifiers vs raw baselines and vs target white-box sum_nll ranking
    det_boot: Dict[str, Any] = {}
    if both:
        for ck, bk in (
            ("olmo_post_brier_lora", "olmo_base_yesno"),
            ("qwen_post_brier_lora", "qwen_base_yesno"),
            ("ext_ensemble_lora", "ext_ensemble_base"),
            ("ext_ensemble_lora", "olmo_post_brier_lora"),
            ("ext_ensemble_lora", "qwen_post_brier_lora"),
        ):
            det_boot[f"{ck}_vs_{bk}"] = _add_mc_p(
                paired_bootstrap_compare(g_y, probs[ck], probs[bk], n_boot=n_boot, seed=seed, u2_cov=0.50),
                n_boot,
            )
            det_boot[f"{ck}_vs_{bk}"]["raw_ece"] = _add_mc_p(
                _paired_raw_brier_ece_bootstrap(g_y, probs[ck], probs[bk], n_boot=n_boot, seed=seed),
                n_boot,
            )
        # Rank-only comparison vs target white-box sum_nll (using pseudo-prob rank scaling for paired_bootstrap_compare)
        for ck in ("olmo_post_brier_lora", "qwen_post_brier_lora", "ext_ensemble_lora"):
            det_boot[f"{ck}_vs_target_whitebox_sum_nll_rank"] = _add_mc_p(
                paired_bootstrap_compare(g_y, probs[ck], wb_neg_sum, n_boot=n_boot, seed=seed, u2_cov=0.50),
                n_boot,
            )

    # Best-of-8 black-box correction + zero-tuning Bayes U_2@2/3 & U_1@1/2
    sel_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    sel_data["greedy_always_answer"] = (g_y, np.ones(n, dtype=np.float64))
    mv_res = [_select_majority_vote(cs) for cs in cands_slice]
    sel_data["majority_vote_sc8"] = (
        np.asarray([int(cands_slice[i][mv_res[i][0]]["correct"]) for i in range(n)], dtype=np.int64),
        np.asarray([float(mv_res[i][1]) for i in range(n)], dtype=np.float64),
    )
    # White-box reference Best-of-8
    sn_idx = [min(range(len(cs)), key=lambda j: (float(cs[j]["sum_nll"]), j)) for cs in cands_slice]
    sel_data["target_min_sum_nll_whitebox_ref"] = (
        np.asarray([int(cands_slice[i][sn_idx[i]]["correct"]) for i in range(n)], dtype=np.int64),
        np.ones(n, dtype=np.float64),
    )
    for sname, who, arm in (
        ("olmo_base_yesno", "olmo2_7b", "base_native_post_yesno"),
        ("olmo_distill_nll", "olmo2_7b", "post_brier_distill_nll"),
        ("olmo_post_brier_lora", "olmo2_7b", "post_brier_lora"),
        ("qwen_base_yesno", "qwen25_7b", "base_native_post_yesno"),
        ("qwen_distill_nll", "qwen25_7b", "post_brier_distill_nll"),
        ("qwen_post_brier_lora", "qwen25_7b", "post_brier_lora"),
    ):
        idxs = [max(range(len(cs)), key=lambda j: (float(cs[j]["scores"][who][arm]["logit"]), -j)) for cs in cands_slice]
        sel_data[sname] = (
            np.asarray([int(cands_slice[i][idxs[i]]["correct"]) for i in range(n)], dtype=np.int64),
            np.asarray([float(cands_slice[i][idxs[i]]["scores"][who][arm]["prob"]) for i in range(n)], dtype=np.float64),
        )
    ens_idx = [
        max(
            range(len(cs)),
            key=lambda j: (
                0.5 * float(cs[j]["scores"]["olmo2_7b"]["post_brier_lora"]["prob"])
                + 0.5 * float(cs[j]["scores"]["qwen25_7b"]["post_brier_lora"]["prob"]),
                -j,
            ),
        )
        for cs in cands_slice
    ]
    sel_data["ext_ensemble_lora"] = (
        np.asarray([int(cands_slice[i][ens_idx[i]]["correct"]) for i in range(n)], dtype=np.int64),
        np.asarray([
            0.5 * float(cands_slice[i][ens_idx[i]]["scores"]["olmo2_7b"]["post_brier_lora"]["prob"])
            + 0.5 * float(cands_slice[i][ens_idx[i]]["scores"]["qwen25_7b"]["post_brier_lora"]["prob"])
            for i in range(n)
        ], dtype=np.float64),
    )

    oracle_y = np.asarray([int(any(int(c["correct"]) == 1 for c in cs)) for cs in cands_slice], dtype=np.int64)
    oracle_acc = float(np.mean(oracle_y))
    g_acc = float(np.mean(g_y))
    bo8: Dict[str, Any] = {"oracle_pass_at_8": {"acc": round(oracle_acc, 4), "correct": int(np.sum(oracle_y))}}
    u2_stats: Dict[str, Any] = {}
    u1_stats: Dict[str, Any] = {}
    u2_vecs: Dict[str, np.ndarray] = {}
    u1_vecs: Dict[str, np.ndarray] = {}
    for sname, (sy, sp) in sel_data.items():
        fixes = int(np.sum((g_y == 0) & (sy == 1)))
        harms = int(np.sum((g_y == 1) & (sy == 0)))
        acc = float(np.mean(sy))
        headroom = oracle_acc - g_acc
        bo8[sname] = {
            "acc": round(acc, 4),
            "correct": int(np.sum(sy)),
            "delta_pp": round(100.0 * (acc - g_acc), 2),
            "fixes": fixes,
            "harms": harms,
            "net": fixes - harms,
            "pct_oracle_headroom": round(100.0 * (acc - g_acc) / headroom, 1) if headroom > 1e-6 else None,
            "sel_brier": round(brier_score(sp, sy), 6) if "whitebox" not in sname else None,
            "sel_ece": round(ece(sp, sy, n_bins=10), 6) if "whitebox" not in sname else None,
        }
        if "whitebox" not in sname:
            u2_vecs[sname], u2_stats[sname] = _bayes_utility_vec(sy, sp, TAU_U2, 2.0)
            u1_vecs[sname], u1_stats[sname] = _bayes_utility_vec(sy, sp, TAU_U1, 1.0)

    acc_boot: Dict[str, Any] = {}
    u2_boot: Dict[str, Any] = {}
    u1_boot: Dict[str, Any] = {}
    for ck in ("olmo_post_brier_lora", "qwen_post_brier_lora", "ext_ensemble_lora"):
        for bk in ("greedy_always_answer", "majority_vote_sc8", "olmo_base_yesno", "qwen_base_yesno", "olmo_distill_nll", "qwen_distill_nll"):
            acc_boot[f"{ck}_vs_{bk}"] = paired_acc_bootstrap(sel_data[ck][0], sel_data[bk][0], n_boot, seed)
            if acc_boot[f"{ck}_vs_{bk}"]["p_two_sided"] == 0.0:
                acc_boot[f"{ck}_vs_{bk}"]["p_mc_bound"] = round(1.0 / float(n_boot + 1), 6)
            u2_boot[f"{ck}_vs_{bk}"] = _paired_sum_bootstrap(u2_vecs[ck], u2_vecs[bk], n_boot, seed)
            u1_boot[f"{ck}_vs_{bk}"] = _paired_sum_bootstrap(u1_vecs[ck], u1_vecs[bk], n_boot, seed)

    return {
        "n": n,
        "base_acc": round(g_acc, 4),
        "greedy_detection": {"metrics": det, "bootstrap": det_boot},
        "best_of_8": {"selectors": bo8, "bootstrap": acc_boot},
        "bayes_u2_two_thirds": {"stats": u2_stats, "bootstrap": u2_boot},
        "bayes_u1_half": {"stats": u1_stats, "bootstrap": u1_boot},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="True Weight-Free Black-Box 3rd-Family Verifier Test")
    parser.add_argument("--target-model", default=DEFAULT_TARGET)
    parser.add_argument("--ckpt-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--k-cands", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--score-batch-size", type=int, default=16)
    parser.add_argument("--infer-batch-size", type=int, default=64)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy import

    t0 = time.monotonic()
    _set_seed(args.seed)
    ckpt_root = Path(args.ckpt_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tqa_items, _ = load_triviaqa_ood(1000, seed=42)
    cold_items = build_cold_items()
    all_items = list(tqa_items) + list(cold_items)
    idx_map = {
        "triviaqa_val": list(range(len(tqa_items))),
        "national_capitals": [i for i, it in enumerate(all_items) if it.domain == "national_capitals"],
        "chemical_elements": [i for i, it in enumerate(all_items) if it.domain == "chemical_elements"],
        "cold_combined": [i for i, it in enumerate(all_items) if it.domain in ("national_capitals", "chemical_elements")],
        "all_combined": list(range(len(all_items))),
    }
    print(f"Loaded target={args.target_model} | items={len(all_items)} (tqa={len(tqa_items)}, cold={len(cold_items)})", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    # Phase 1: Unseen 3rd-family target generates K=8 text outputs (ZERO adapter!)
    print(f"=== Phase 1: Unseen Target ({args.target_model}) Generate K={args.k_cands} ===", flush=True)
    t_tok = AutoTokenizer.from_pretrained(args.target_model)
    if t_tok.pad_token_id is None:
        t_tok.pad_token_id = t_tok.eos_token_id
    t_mdl = AutoModelForCausalLM.from_pretrained(args.target_model, torch_dtype=dtype).to(device)
    t_mdl.eval()
    for p in t_mdl.parameters():
        p.requires_grad_(False)
    cands = _generate_pool(
        t_mdl, t_tok, all_items, device, args.k_cands, args.temperature, args.top_p,
        args.infer_batch_size, True, args.seed + 5000, tag="target_3rd_family",
    )
    del t_mdl, t_tok
    _free_cuda()

    uniq_keys, lookup = _dedup_candidates(cands)
    print(f"  Deduplicated {len(all_items) * args.k_cands} outputs -> {len(uniq_keys)} unique (item, text) pairs.", flush=True)

    # Phases 2 & 3: STRICT BLACK-BOX scoring by frozen external verifiers (TEXT ONLY!)
    for vkey in ("olmo2_7b", "qwen25_7b"):
        print(f"=== Blind External Verifier: {vkey} ===", flush=True)
        rj = json.loads((ckpt_root / vkey / "results.json").read_text(encoding="utf-8"))
        cfg = rj["config"]
        v_tok = AutoTokenizer.from_pretrained(OOD_MODELS[vkey])
        if v_tok.pad_token_id is None:
            v_tok.pad_token_id = v_tok.eos_token_id
        yi = _single_token_id(v_tok, "YES")
        ni = _single_token_id(v_tok, "NO")
        v_mdl = AutoModelForCausalLM.from_pretrained(OOD_MODELS[vkey], torch_dtype=dtype).to(device)
        v_mdl.eval()
        for p in v_mdl.parameters():
            p.requires_grad_(False)
        logits_by_arm = _score_unique_with_verifier_model(
            v_mdl, v_tok, all_items, uniq_keys, ckpt_root / vkey,
            yi, ni, device, args.score_batch_size, bool(cfg.get("chat_template", True)),
            int(cfg.get("lora_r", 16)), float(cfg.get("lora_alpha", 32.0)),
            tag=f"{vkey}->target",
        )
        _attach_scores(cands, lookup, vkey, logits_by_arm)
        del v_mdl, v_tok
        _free_cuda()

    _save_cands_jsonl(out_dir / "target_3rd_family_scored_cands.jsonl", all_items, cands)

    splits: Dict[str, Any] = {}
    for sname, idxs in idx_map.items():
        ev = _eval_blackbox_slice([cands[i] for i in idxs], args.n_boot, args.seed)
        splits[sname] = ev
        dm = ev["greedy_detection"]["metrics"]
        u2 = ev["bayes_u2_two_thirds"]["stats"]
        bo = ev["best_of_8"]["selectors"]
        print(
            f"=== {sname} (n={ev['n']}, target_acc={ev['base_acc']:.4f}, oracle@8={bo['oracle_pass_at_8']['acc']:.4f}) ===\n"
            f"  DET: whitebox_sum_nll a={dm.get('target_sum_nll_whitebox_ref',{}).get('auroc')} | "
            f"olmo_lora a={dm['olmo_post_brier_lora']['auroc']} e={dm['olmo_post_brier_lora']['ece']:.4f} | "
            f"qwen_lora a={dm['qwen_post_brier_lora']['auroc']} e={dm['qwen_post_brier_lora']['ece']:.4f} | "
            f"ens_lora a={dm['ext_ensemble_lora']['auroc']} b={dm['ext_ensemble_lora']['brier']:.4f} e={dm['ext_ensemble_lora']['ece']:.4f}\n"
            f"  U2@2/3: greedy={u2['greedy_always_answer']['total_u']:+.0f} SC8={u2['majority_vote_sc8']['total_u']:+.0f} "
            f"olmo_raw={u2['olmo_base_yesno']['total_u']:+.0f} qwen_raw={u2['qwen_base_yesno']['total_u']:+.0f} | "
            f"olmo_lora={u2['olmo_post_brier_lora']['total_u']:+.0f} (cov={u2['olmo_post_brier_lora']['coverage']:.2f}) "
            f"qwen_lora={u2['qwen_post_brier_lora']['total_u']:+.0f} (cov={u2['qwen_post_brier_lora']['coverage']:.2f}) "
            f"ens_lora={u2['ext_ensemble_lora']['total_u']:+.0f} (cov={u2['ext_ensemble_lora']['coverage']:.2f})\n"
            f"  BO8: SC8={bo['majority_vote_sc8']['acc']:.4f}({bo['majority_vote_sc8']['delta_pp']:+.2f}pp) "
            f"wb_nll={bo['target_min_sum_nll_whitebox_ref']['acc']:.4f}({bo['target_min_sum_nll_whitebox_ref']['delta_pp']:+.2f}pp) | "
            f"olmo={bo['olmo_post_brier_lora']['acc']:.4f}({bo['olmo_post_brier_lora']['delta_pp']:+.2f}pp,{bo['olmo_post_brier_lora']['fixes']}:{bo['olmo_post_brier_lora']['harms']}) "
            f"qwen={bo['qwen_post_brier_lora']['acc']:.4f}({bo['qwen_post_brier_lora']['delta_pp']:+.2f}pp,{bo['qwen_post_brier_lora']['fixes']}:{bo['qwen_post_brier_lora']['harms']}) "
            f"ens={bo['ext_ensemble_lora']['acc']:.4f}({bo['ext_ensemble_lora']['delta_pp']:+.2f}pp,{bo['ext_ensemble_lora']['fixes']}:{bo['ext_ensemble_lora']['harms']})",
            flush=True,
        )

    out_obj: Dict[str, Any] = {
        "config": vars(args),
        "splits": splits,
        "total_seconds": round(time.monotonic() - t0, 2),
    }
    res_bytes = json.dumps(out_obj, indent=2, sort_keys=True).encode("utf-8")
    res_path = out_dir / "blackbox_3rd_family_results.json"
    res_path.write_bytes(res_bytes)

    manifest_lines = [
        f"{_sha256_file(p)}  {p.name}"
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (out_dir / "SHA256SUMS").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"TRACK3_BLACKBOX_DONE {res_path} sha256={_sha256_bytes(res_bytes)[:16]} seconds={out_obj['total_seconds']}", flush=True)


if __name__ == "__main__":
    main()
