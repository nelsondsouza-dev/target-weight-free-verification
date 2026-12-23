#!/usr/bin/env python3
"""Extract exact, SHA-256-provenanced Paper #1 v3 metrics from 18 local verified JSONs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "verified_runs"
OUT = ROOT / "paper" / "inputs" / "experimental_log.json"


def load_with_sha(filename: str) -> tuple[dict, str, int]:
    p = DATA / filename
    raw = p.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest(), len(raw)


def main() -> None:
    files = [
        "track3_cold_ood_summary.json",
        "track3_blackbox_llama31_summary.json",
        "track3_v31_summary.json",
        "track3_v31_ood_summary.json",
        "track3_v31_correction_summary.json",
        "track3_v32_rsi_summary.json",
        "track3_v32b_rsi_summary.json",
        "sidequest_a_screen.json",
        "sidequest_a_train.json",
        "sidequest_c_spectrum.json",
        "sidequest_c_ablation_olmo.json",
        "sidequest_c_ablation_qwen.json",
        "v2_t_source_em_results.json",
        "v2_mid_band_lora_results.json",
        "v2_mid_band_lora_rescored_results.json",
        "v3_t_source_em_results.json",
        "v3_sidequest_c_disjoint_results.json",
        "v3_mid_band_controls_results.json",
    ]
    loaded = {}
    sources = {}
    for fn in files:
        obj, sha, nbytes = load_with_sha(fn)
        loaded[fn] = obj
        sources[fn] = {"bytes": nbytes, "sha256": sha}

    cold = loaded["track3_cold_ood_summary.json"]
    bb = loaded["track3_blackbox_llama31_summary.json"]
    v31_s = loaded["track3_v31_summary.json"]["summary"]
    v31_ood = loaded["track3_v31_ood_summary.json"]
    v31_corr = loaded["track3_v31_correction_summary.json"]
    v32_s = loaded["track3_v32_rsi_summary.json"]["summary"]
    v32b_s = loaded["track3_v32b_rsi_summary.json"]["summary"]
    sas = loaded["sidequest_a_screen.json"]
    sat = loaded["sidequest_a_train.json"]
    spec = loaded["sidequest_c_spectrum.json"]
    abl_olmo = loaded["sidequest_c_ablation_olmo.json"]["ablation"]
    abl_qwen = loaded["sidequest_c_ablation_qwen.json"]["ablation"]
    ts_em = loaded["v2_t_source_em_results.json"]
    mb_train = loaded["v2_mid_band_lora_results.json"]
    mb_rescore = loaded["v2_mid_band_lora_rescored_results.json"]
    v3_ts = loaded["v3_t_source_em_results.json"]
    v3_sqc = loaded["v3_sidequest_c_disjoint_results.json"]
    v3_mbc = loaded["v3_mid_band_controls_results.json"]

    # Clean v3.1 PopQA summaries (preserving `scr` and `by_epoch` KL)
    v31_out = {}
    for m in ("olmo2_7b", "qwen25_7b"):
        ms = v31_s[m]
        v31_out[m] = {
            "split": ms["split"],
            "base_acc": ms["base_acc"],
            "controls": {
                k: {sp: v[sp] for sp in ("dev", "scr") if sp in v}
                for k, v in ms["controls"].items()
            },
            "arms": {
                arm: {
                    "best_ep": av.get("best_ep"),
                    "dev": av.get("dev"),
                    "scr": av.get("scr"),
                    "dev_platt_scr": av.get("dev_platt_scr"),
                    "by_epoch": av.get("by_epoch"),
                }
                for arm, av in ms["arms"].items()
            },
        }

    # Sidequest C complete (zero missing cells!)
    sq_c_out = {}
    for m, abl in (("olmo2_7b", abl_olmo), ("qwen25_7b", abl_qwen)):
        b0 = abl["masks"]["base_zero"]["auroc"]
        f1 = abl["masks"]["full_lora"]["auroc"]
        ad = spec["adapters"][m]
        sq_c_out[m] = {
            "n_items": abl["n_items"],
            "base_acc": abl["base_acc"],
            "top4_layers": abl["top4_layers"],
            "depth_center_of_mass": ad["depth_center_of_mass"],
            "quarter_energy_pct": ad["quarter_energy_pct"],
            "proj_energy_pct": ad["proj_energy_pct"],
            "family_energy_pct": ad["family_energy_pct"],
            "masks": {
                k: {
                    **v,
                    "lift_retained_pct": round(100.0 * (v["auroc"] - b0) / (f1 - b0), 1),
                }
                for k, v in abl["masks"].items()
            },
        }

    # Native mid-band LoRA (in-domain PopQA + rescored real-prompt OOD)
    mb_in_domain = {}
    for m in ("olmo2_7b", "qwen25_7b"):
        md = mb_train["models"][m]
        mb_in_domain[m] = {
            "band_layers_inclusive": md["band_layers_inclusive"],
            "n_wrapped_linears": md["n_wrapped_linears"],
            "best_ep": md["best_ep"],
            "by_epoch": [
                {
                    "epoch": ep["epoch"],
                    "loss": ep["loss"],
                    "kl": ep["kl"],
                    "dev": {k: ep["dev"][k] for k in ("auroc", "brier", "ece", "log_loss")},
                    "scr": {k: ep["screen"][k] for k in ("auroc", "brier", "ece", "log_loss")},
                }
                for ep in md["by_epoch"]
            ],
        }

    log = {
        "schema_version": "paper1_v3_complete_local_sha256",
        "sources": sources,
        "notes": {
            "v2_mid_band_lora_results.json": "In-domain PopQA epoch metrics valid; original OOD table had blank-prompt bug and is superseded by v2_mid_band_lora_rescored_results.json.",
            "v2_t_source_em_results.json": "Archived v2 run (mixed priors / greedy-only EM); superseded by v3_t_source_em_results.json (unified pi_src_dev, LLR-only T_LLR, single flattened EM fit, direct conditional shift).",
            "sidequest_c_ablation": "Archived seed=42 run (500/500 overlap with Llama eval TriviaQA); superseded in main text by v3_sidequest_c_disjoint_results.json (seed=1337, 0/971 overlap).",
            "sidequest_a_priors": "sidequest_a_screen.json uses screen priors (0.1037/0.0875); sidequest_a_train.json uses train priors (0.1208/0.1145). Never mix priors silently.",
        },
        "track3_v31_popqa": v31_out,
        "track3_v31_ood": v31_ood.get("summary", v31_ood),
        "track3_v31_raw_audit": v31_corr["summary"].get("raw_audit"),
        "track3_cold_ood": cold["domains"],
        "track3_blackbox_llama31": bb["splits"],
        "track3_v32_rsi_negative_result": {
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "config": v32_s.get("config"),
            "frozen_base": v32_s.get("frozen_base"),
            "dataset_diag_stats": v32_s.get("dataset_diag_stats"),
            "arms": {
                k: {kk: v.get(kk) for kk in ("n_examples", "train_steps", "popqa_screen_acc", "triviaqa_val_acc", "triviaqa_vs_base", "popqa_vs_base")}
                for k, v in v32_s["arms"].items()
            },
        },
        "track3_v32b_dpo_collapse": {
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "config": v32b_s.get("config"),
            "frozen_base": v32b_s.get("frozen_base"),
            "dataset_diag_stats": v32b_s.get("dataset_diag_stats"),
            "arms": {
                k: {"n_pairs": v.get("n_pairs"), "by_epoch": v.get("by_epoch")}
                for k, v in v32b_s["arms"].items()
            },
        },
        "sidequest_a_screen": {"source_priors": sas["source_priors"], "results": sas["results"]},
        "sidequest_a_train": {"source_priors": sat["source_priors"], "results": sat["results"]},
        "v2_t_source_and_bcts_em": ts_em,
        "v3_t_source_llr_and_conditional_shift": v3_ts,
        "sidequest_c_quarter_band_ablation": sq_c_out,
        "v3_sidequest_c_disjoint": v3_sqc,
        "v3_mid_band_controls": v3_mbc,
        "v2_native_mid_band_lora": {
            "config": {k: mb_train["config"][k] for k in ("epochs", "batch_size", "lr", "kl_beta", "brier_weight", "lora_r", "lora_alpha", "max_items", "n_boot", "seed")},
            "in_domain_popqa": mb_in_domain,
            "ood_rescored_real_prompts": mb_rescore["models"],
            "prompt_coverage_verified": mb_rescore["prompt_coverage_verified"],
            "n_reconstructed_prompts": mb_rescore["n_reconstructed_prompts"],
        },
    }

    OUT.write_text(json.dumps(log, indent=2) + "\n")
    # Strict assertions
    assert sq_c_out["qwen25_7b"]["masks"]["only_Q2"]["auroc"] == 0.8484
    assert sq_c_out["olmo2_7b"]["masks"]["only_Q2"]["auroc"] == 0.8137
    assert mb_rescore["prompt_coverage_verified"] is True
    assert round(ts_em["source_dev_calibration"]["olmo2_7b"]["T_source"], 3) == 1.441
    assert v31_out["olmo2_7b"]["arms"]["post_brier_lora"]["by_epoch"][1]["kl"] == 0.00872
    assert v32b_s["arms"]["arm_verifier_dpo_p30"]["n_pairs"] == 413
    assert v3_sqc["models"]["olmo2_7b"]["masks"]["only_Q2"]["auroc"] == 0.8259
    assert v3_sqc["models"]["qwen25_7b"]["masks"]["only_Q3"]["auroc"] == 0.8813
    assert v3_mbc["prompt_lookup_audit"]["n_conflicting_prompt_collisions"] == 0
    assert v3_ts["unified_source_prior"] == "pi_src_dev"
    assert "drive_verified_pending_local_sync" not in log
    assert "queued_a100_v2_slots" not in log
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes) — 18 local SHA-256 JSONs, ALL assertions passed!")


if __name__ == "__main__":
    main()
