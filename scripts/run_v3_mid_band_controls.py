#!/usr/bin/env python3
"""Paper #1 v3 (~25-28 min A100, crash-resumable): End-to-end Fig. 1 + Mid-Band Controls.

Closes Round 2 peer-review blockers:
  - V-B1: Tests Figure 1 END-TO-END (`Mid-Band LoRA -> Saerens EM`, both single and
          2-model mid-band ensemble) with raw + flattened EM metrics.
  - B2 / V-B2: Causal control matrix isolating layer restriction vs LR vs param count:
      qwen25_7b (28L): full_lr1e4 (r=16), full_r4_lr1e4 (r=4, alpha=8), only_Q1/Q2/Q4 (r=16)
      olmo2_7b  (32L): full_lr1e4 (r=16), full_r4_lr1e4 (r=4, alpha=8), only_Q1/Q4 (r=16)
  - V-B3: Reports exact two-sided McNemar p-values, 10k add-one bootstrap 95% CIs (floor
          2/10001 ≈ 0.0002, never "<1e-4"), untrained base prompts, and SC@8 on every cell.
  - V-Mo1: Audits duplicate TriviaQA `item_id`s (checks prompt text identity on collisions).

Usage (on Colab A100):
  python run_v3_mid_band_controls.py \
      --existing-mid-dir ./runs/paper1_v2/mid_band_lora \
      --ckpt-root __REPO_SCRIPTS__1_5053cf27 \
      --blackbox-jsonl ./runs/track3_blackbox_llama31_8b_5053cf27/target_3rd_family_scored_cands.jsonl \
      --cold-dir ./runs/track3_cold_ood_unsealed_5053cf27 \
      --out-dir ./runs/paper1_v3/mid_band_controls

Local CPU smoke test:
  python run_v3_mid_band_controls.py --self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn

from run_v2_mid_band_lora import (
    DEFAULT_BANDS,
    MODEL_HF_IDS,
    _read_jsonl,
    inject_lora_layers,
)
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
    saerens_em_prior_shift,
    u2_vec,
)
from trainer import LoRALinear, post_brier_step, unwrap_lora

CONTROL_ARMS: Dict[str, List[Dict[str, Any]]] = {
    "qwen25_7b": [
        {"name": "full_lr1e4", "layers": [0, 27], "r": 16, "alpha": 32.0, "lr": 1e-4},
        {"name": "full_r4_lr1e4", "layers": [0, 27], "r": 4, "alpha": 8.0, "lr": 1e-4},
        {"name": "only_Q1_lr1e4", "layers": [0, 6], "r": 16, "alpha": 32.0, "lr": 1e-4},
        {"name": "only_Q2_lr1e4", "layers": [7, 13], "r": 16, "alpha": 32.0, "lr": 1e-4},
        {"name": "only_Q4_lr1e4", "layers": [21, 27], "r": 16, "alpha": 32.0, "lr": 1e-4},
    ],
    "olmo2_7b": [
        {"name": "full_lr1e4", "layers": [0, 31], "r": 16, "alpha": 32.0, "lr": 1e-4},
        {"name": "full_r4_lr1e4", "layers": [0, 31], "r": 4, "alpha": 8.0, "lr": 1e-4},
        {"name": "only_Q1_lr1e4", "layers": [0, 7], "r": 16, "alpha": 32.0, "lr": 1e-4},
        {"name": "only_Q4_lr1e4", "layers": [24, 31], "r": 16, "alpha": 32.0, "lr": 1e-4},
    ],
}


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial p-value (SciPy-free, safe for large n via log-space)."""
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
    """Finite-sample add-one two-sided paired bootstrap p-value (floor = 2/(B+1) ≈ 0.0002)."""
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


def build_prompt_lookup_verified(seed: int = 42, tqa_n: int = 1000) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Reconstruct Track 3 item_id -> prompt and audit duplicate ID collisions."""
    from eval_cold_ood import build_cold_items
    from eval_ood_triviaqa import load_triviaqa_ood

    lookup: Dict[str, str] = {}
    dup_ids: List[str] = []
    conflicting: List[str] = []

    for it in build_cold_items():
        k = str(it.item_id)
        p = str(it.prompt).strip()
        assert p, f"Empty cold prompt for {k}"
        if k in lookup:
            dup_ids.append(k)
            if lookup[k] != p:
                conflicting.append(k)
        lookup[k] = p

    tqa_items, _ = load_triviaqa_ood(max_items=tqa_n, seed=seed)
    for it in tqa_items:
        k = str(it.item_id)
        p = str(it.prompt).strip()
        assert p, f"Empty TriviaQA prompt for {k}"
        if k in lookup:
            dup_ids.append(k)
            if lookup[k] != p:
                conflicting.append(k)
        lookup[k] = p

    audit = {
        "n_cold_and_tqa_loaded": len(lookup) + len(dup_ids),
        "n_unique_ids": len(lookup),
        "n_duplicate_ids": len(dup_ids),
        "n_conflicting_prompt_collisions": len(conflicting),
        "sample_duplicate_ids": dup_ids[:10],
        "sample_conflicting_ids": conflicting[:10],
    }
    return lookup, audit


def _score_matrix(
    model: nn.Module,
    tokenizer: Any,
    rows: Sequence[Dict[str, Any]],
    prompt_lookup: Dict[str, str],
    yes_id: int,
    no_id: int,
    device: str,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (prob_matrix, logit_matrix) of shape (n_rows, k_cands)."""
    from run_colab import _format_question_prompt, score_native_probs

    flat_recs: List[Dict[str, Any]] = []
    key_to_idx: Dict[Tuple[int, str], int] = {}
    row_offsets: List[List[int]] = []
    for i, r in enumerate(rows):
        iid = str(r["item_id"])
        raw_prompt = prompt_lookup[iid].strip()
        prompt_text = _format_question_prompt(tokenizer, raw_prompt, True)
        idxs: List[int] = []
        for c in r["candidates"]:
            txt = str(c["text"])
            k = (i, txt)
            if k not in key_to_idx:
                key_to_idx[k] = len(flat_recs)
                flat_recs.append({"raw_prompt": raw_prompt, "prompt_text": prompt_text, "text": txt})
            idxs.append(key_to_idx[k])
        row_offsets.append(idxs)

    flat_p, flat_l = score_native_probs(
        model, tokenizer, flat_recs, yes_id, no_id,
        include_answer=True, device=device, batch_size=batch_size,
        return_logits=True, use_chat_template=True,
    )
    n = len(rows)
    k_cands = len(rows[0]["candidates"])
    p_mat = np.zeros((n, k_cands), dtype=np.float64)
    l_mat = np.zeros((n, k_cands), dtype=np.float64)
    for i, idxs in enumerate(row_offsets):
        for j, u in enumerate(idxs):
            p_mat[i, j] = float(flat_p[u])
            l_mat[i, j] = float(flat_l[u])
    return p_mat, l_mat


def _base_key_for(rows: Sequence[Dict[str, Any]], who: str) -> str | None:
    scores0 = rows[0]["candidates"][0].get("scores", {}).get(who, {})
    for k in ("base_yesno", "base_native_post", "base_native_post_yesno"):
        if k in scores0:
            return k
    return None


def eval_arm_with_em(
    rows: Sequence[Dict[str, Any]],
    p_raw: np.ndarray,
    l_raw: np.ndarray,
    who: str,
    pi_source: float,
    n_boot: int = 10000,
    seed: int = 42,
    full_who_ref: str | None = None,
) -> Dict[str, Any]:
    """Evaluate raw + single-flattened Saerens EM vs greedy, SC@8, full_lora, and untrained base."""
    n = len(rows)
    greedy_y, sc_y, sc_conf, _, _ = extract_sc8(rows)
    all_y = np.asarray([[int(c["correct"]) for c in r["candidates"]] for r in rows], dtype=np.int64)
    sc_u2_v = u2_vec(sc_y, sc_conf, penalty=2.0)

    # Single flattened EM fit
    pi_em_f, p_em_flat = saerens_em_prior_shift(l_raw.ravel(), pi_source=pi_source, is_logits=True)
    p_em = p_em_flat.reshape(l_raw.shape)
    clip_hit = bool(pi_em_f <= 0.0205 or pi_em_f >= 0.9795)

    def summarize(pm: np.ndarray) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        bj = np.argmax(pm, axis=1)
        by = all_y[np.arange(n), bj]
        bp = pm[np.arange(n), bj]
        gm = pm[:, 0]
        au = auroc(greedy_y, gm)
        d = {
            "auroc": round(au, 4) if au is not None else None,
            "brier": round(brier_score(greedy_y, gm), 4),
            "ece": round(ece(greedy_y, gm, n_bins=10), 4),
            "bo8_acc": round(float(np.mean(by)), 4),
            "bo8_u2": bayes_utility(by, bp, penalty=2.0)["total_u"],
            "mcnemar_vs_greedy": mcnemar_pair(by, greedy_y),
            "boot_u2_vs_sc8": paired_boot_addone(u2_vec(by, bp), sc_u2_v, n_boot=n_boot, seed=seed, is_sum=True),
        }
        return d, by, u2_vec(by, bp)

    raw_d, raw_by, raw_u2v = summarize(p_raw)
    em_d, em_by, em_u2v = summarize(p_em)
    em_d["pi_em"] = round(float(pi_em_f), 4)
    em_d["pi_source"] = round(pi_source, 6)
    em_d["clip_hit"] = clip_hit

    res: Dict[str, Any] = {
        "n": n,
        "pi_true_greedy": round(float(np.mean(greedy_y)), 4),
        "greedy_acc": round(float(np.mean(greedy_y)), 4),
        "greedy_u2": bayes_utility(greedy_y, np.ones(n), penalty=2.0)["total_u"],
        "sc8_acc": round(float(np.mean(sc_y)), 4),
        "sc8_u2": bayes_utility(sc_y, sc_conf, penalty=2.0)["total_u"],
        "raw": raw_d,
        "saerens_em": em_d,
    }

    # Reference: full-depth post_brier_lora
    ref_who = full_who_ref or who
    if ref_who in rows[0]["candidates"][0].get("scores", {}) and "post_brier_lora" in rows[0]["candidates"][0]["scores"][ref_who]:
        p_full = np.asarray(
            [[float(c["scores"][ref_who]["post_brier_lora"]["prob"]) for c in r["candidates"]] for r in rows],
            dtype=np.float64,
        )
        full_d, full_by, full_u2v = summarize(p_full)
        res["full_lora_ref"] = full_d
        res["raw"]["mcnemar_vs_full_lora"] = mcnemar_pair(raw_by, full_by)
        res["raw"]["boot_u2_vs_full_lora"] = paired_boot_addone(raw_u2v, full_u2v, n_boot=n_boot, seed=seed, is_sum=True)

    # Reference: untrained base prompt (same verifier family)
    bkey = _base_key_for(rows, ref_who)
    if bkey is not None:
        p_base = np.asarray(
            [[float(c["scores"][ref_who][bkey]["prob"]) for c in r["candidates"]] for r in rows],
            dtype=np.float64,
        )
        base_d, base_by, base_u2v = summarize(p_base)
        base_d["key"] = bkey
        res["untrained_base_ref"] = base_d
        res["raw"]["mcnemar_vs_base"] = mcnemar_pair(raw_by, base_by)
        res["em_vs_base_u2"] = paired_boot_addone(em_u2v, base_u2v, n_boot=n_boot, seed=seed, is_sum=True)
    return res


def eval_ensemble_with_em(
    rows: Sequence[Dict[str, Any]],
    l_olmo: np.ndarray,
    l_qwen: np.ndarray,
    pi_src_olmo: float,
    pi_src_qwen: float,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """End-to-end Fig. 1 2-model mid-band ensemble (EM per verifier -> average probabilities)."""
    n = len(rows)
    greedy_y, sc_y, sc_conf, _, _ = extract_sc8(rows)
    all_y = np.asarray([[int(c["correct"]) for c in r["candidates"]] for r in rows], dtype=np.int64)
    sc_u2_v = u2_vec(sc_y, sc_conf, penalty=2.0)

    p_raw = 0.5 * (_sigmoid(l_olmo) + _sigmoid(l_qwen))
    pi_o, po_flat = saerens_em_prior_shift(l_olmo.ravel(), pi_source=pi_src_olmo, is_logits=True)
    pi_q, pq_flat = saerens_em_prior_shift(l_qwen.ravel(), pi_source=pi_src_qwen, is_logits=True)
    p_em = 0.5 * (po_flat.reshape(l_olmo.shape) + pq_flat.reshape(l_qwen.shape))

    def s(pm: np.ndarray) -> Dict[str, Any]:
        bj = np.argmax(pm, axis=1)
        by = all_y[np.arange(n), bj]
        bp = pm[np.arange(n), bj]
        au = auroc(greedy_y, pm[:, 0])
        return {
            "auroc": round(au, 4) if au is not None else None,
            "brier": round(brier_score(greedy_y, pm[:, 0]), 4),
            "ece": round(ece(greedy_y, pm[:, 0], n_bins=10), 4),
            "bo8_acc": round(float(np.mean(by)), 4),
            "bo8_u2": bayes_utility(by, bp, penalty=2.0)["total_u"],
            "mcnemar_vs_greedy": mcnemar_pair(by, greedy_y),
            "boot_u2_vs_sc8": paired_boot_addone(u2_vec(by, bp), sc_u2_v, n_boot=n_boot, seed=seed, is_sum=True),
        }

    return {
        "n": n,
        "pi_true_greedy": round(float(np.mean(greedy_y)), 4),
        "pi_em_olmo": round(float(pi_o), 4),
        "pi_em_qwen": round(float(pi_q), 4),
        "clip_hit_olmo": bool(pi_o <= 0.0205 or pi_o >= 0.9795),
        "clip_hit_qwen": bool(pi_q <= 0.0205 or pi_q >= 0.9795),
        "sc8_acc": round(float(np.mean(sc_y)), 4),
        "sc8_u2": bayes_utility(sc_y, sc_conf, penalty=2.0)["total_u"],
        "raw": s(p_raw),
        "saerens_em_then_avg": s(p_em),
    }


def _train_control_arm(
    who: str,
    spec: Dict[str, Any],
    tokenizer: Any,
    tr_recs: List[Dict[str, Any]],
    dv_recs: List[Dict[str, Any]],
    sc_recs: List[Dict[str, Any]],
    tr_y: np.ndarray,
    dv_y: np.ndarray,
    sc_y: np.ndarray,
    yes_id: int,
    no_id: int,
    device: str,
    dtype: torch.dtype,
    args: argparse.Namespace,
    out_ckpt: Path,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    from transformers import AutoModelForCausalLM
    from run_colab import _build_padded_batch, _eval_metrics, _lm_logits_fn, _make_lr_scheduler, _set_seed, score_native_probs

    _set_seed(args.seed)
    lo_l, hi_l = spec["layers"]
    allowed = set(range(lo_l, hi_l + 1))
    hf_id = MODEL_HF_IDS[who]

    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype).to(device)
    model.eval()
    params, wrapped = inject_lora_layers(model, allowed_layers=allowed, r=spec["r"], alpha=spec["alpha"])
    n_trainable_params = sum(p.numel() for p in params)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    steps_per_ep = (len(tr_recs) + args.batch_size - 1) // args.batch_size
    opt = torch.optim.AdamW(params, lr=spec["lr"])
    sched = _make_lr_scheduler(opt, max(1, steps_per_ep * args.epochs))

    best_dev_a = -1.0
    best_ep = 1
    best_state: Dict[str, torch.Tensor] | None = None
    by_epoch: List[Dict[str, Any]] = []
    t0 = time.monotonic()

    for ep in range(args.epochs):
        perm = np.random.permutation(len(tr_recs))
        ep_losses, ep_kls = [], []
        for start in range(0, len(perm), args.batch_size):
            idx = perm[start : start + args.batch_size]
            chunk = [tr_recs[int(i)] for i in idx]
            inp, attn_mask, p_lens, c_lens, end_pos = _build_padded_batch(
                tokenizer, chunk, True, device, use_chat_template=True
            )
            y_t = torch.tensor([tr_y[int(i)] for i in idx], dtype=torch.float32, device=device)
            info = post_brier_step(
                model, model, opt, inp, p_lens, c_lens, end_pos, y_t,
                yes_id, no_id, _lm_logits_fn,
                kl_beta=args.kl_beta, brier_weight=args.brier_weight, attention_mask=attn_mask,
            )
            sched.step()
            ep_losses.append(info["loss"])
            if "kl_loss" in info:
                ep_kls.append(info["kl_loss"])

        dv_p, _ = score_native_probs(model, tokenizer, dv_recs, yes_id, no_id, True, device, batch_size=args.batch_size, return_logits=True, use_chat_template=True)
        sc_p, _ = score_native_probs(model, tokenizer, sc_recs, yes_id, no_id, True, device, batch_size=args.batch_size, return_logits=True, use_chat_template=True)
        dv_m = _eval_metrics(dv_p, dv_y)
        sc_m = _eval_metrics(sc_p, sc_y)
        mean_kl = round(float(np.mean(ep_kls)), 5) if ep_kls else None
        by_epoch.append({"epoch": ep + 1, "loss": round(float(np.mean(ep_losses)), 5), "kl": mean_kl, "dev": dv_m, "screen": sc_m})
        print(f"  [{who} {spec['name']}] ep {ep+1}/{args.epochs} loss={np.mean(ep_losses):.4f} kl={mean_kl} dev_a={dv_m['auroc']} scr_a={sc_m['auroc']} scr_ece={sc_m['ece']:.4f}", flush=True)
        cur_a = dv_m["auroc"] if dv_m["auroc"] is not None else -1.0
        if cur_a > best_dev_a or best_state is None:
            best_dev_a = cur_a
            best_ep = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}

    assert best_state is not None
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_ckpt)
    unwrap_lora(model)
    del model, opt, sched, params
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta = {
        "spec": spec,
        "n_wrapped_linears": len(wrapped),
        "n_trainable_params": int(n_trainable_params),
        "best_ep": best_ep,
        "by_epoch": by_epoch,
        "train_seconds": round(time.monotonic() - t0, 2),
    }
    return best_state, meta


def _eval_state_on_targets(
    who: str,
    spec: Dict[str, Any],
    state: Dict[str, torch.Tensor],
    tokenizer: Any,
    eval_rows: Dict[str, List[Dict[str, Any]]],
    prompt_lookup: Dict[str, str],
    yes_id: int,
    no_id: int,
    pi_source: float,
    device: str,
    dtype: torch.dtype,
    batch_size: int,
    n_boot: int,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    from transformers import AutoModelForCausalLM

    lo_l, hi_l = spec["layers"]
    model = AutoModelForCausalLM.from_pretrained(MODEL_HF_IDS[who], dtype=dtype).to(device)
    model.eval()
    _, wrapped = inject_lora_layers(model, allowed_layers=set(range(lo_l, hi_l + 1)), r=spec["r"], alpha=spec["alpha"])
    sd = model.state_dict()
    for k, v in state.items():
        sd[k].copy_(v.to(device))
    assert len(state) == len(wrapped) * 2

    out: Dict[str, Any] = {}
    logits_cache: Dict[str, np.ndarray] = {}
    for tkey, rows in eval_rows.items():
        if who not in rows[0]["candidates"][0].get("scores", {}):
            continue
        p_mat, l_mat = _score_matrix(model, tokenizer, rows, prompt_lookup, yes_id, no_id, device, batch_size=batch_size)
        logits_cache[tkey] = l_mat
        by_dom: Dict[str, List[int]] = {"all_combined": list(range(len(rows)))}
        for i, r in enumerate(rows):
            by_dom.setdefault(infer_domain(r.get("item_id", "")), []).append(i)
        out[tkey] = {}
        for dname, idxs in sorted(by_dom.items()):
            sub_rows = [rows[i] for i in idxs]
            out[tkey][dname] = eval_arm_with_em(
                sub_rows, p_mat[idxs], l_mat[idxs], who=who, pi_source=pi_source, n_boot=n_boot, seed=seed
            )

    unwrap_lora(model)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out, logits_cache


def run_self_test() -> int:
    # 1. Exact McNemar verification against known headline cells
    p_olmo_vs_greedy = exact_mcnemar_p(11, 3)
    p_qwen_self = exact_mcnemar_p(0, 9)
    assert abs(p_olmo_vs_greedy - 0.057373) < 1e-4, f"McNemar(11,3)={p_olmo_vs_greedy}"
    assert abs(p_qwen_self - 0.003906) < 1e-4, f"McNemar(0,9)={p_qwen_self}"

    # 2. Parameter-count equivalence: full_r4 == 1/4 of full_r16 == only_Q1_r16
    class TinyAttn(nn.Module):
        def __init__(self, d: int = 16) -> None:
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

    class TinyBlock(nn.Module):
        def __init__(self, d: int = 16) -> None:
            super().__init__()
            self.self_attn = TinyAttn(d)

    class TinyLM(nn.Module):
        def __init__(self, L: int = 28) -> None:
            super().__init__()
            self.layers = nn.ModuleList([TinyBlock() for _ in range(L)])

    m_full = TinyLM(28)
    p_full, _ = inject_lora_layers(m_full, set(range(28)), r=16, alpha=32.0)
    n_full = sum(p.numel() for p in p_full)
    m_r4 = TinyLM(28)
    p_r4, _ = inject_lora_layers(m_r4, set(range(28)), r=4, alpha=8.0)
    n_r4 = sum(p.numel() for p in p_r4)
    m_q = TinyLM(28)
    p_q, _ = inject_lora_layers(m_q, set(range(7)), r=16, alpha=32.0)
    n_q = sum(p.numel() for p in p_q)
    assert n_r4 * 4 == n_full and n_q == n_r4, f"Param mismatch: full={n_full} r4={n_r4} q={n_q}"

    # 3. Add-one bootstrap floor check
    a = np.ones(50)
    b = np.zeros(50)
    bt = paired_boot_addone(a, b, n_boot=10000, seed=42, is_sum=True)
    assert bt["p_two_sided"] >= 2.0 / 10001.0 - 1e-9, f"Floor violated: {bt}"
    print(f"SELF_TEST_PASS mcnemar(11,3)={p_olmo_vs_greedy:.6f} mcnemar(0,9)={p_qwen_self:.6f} params(full={n_full},r4={n_r4},Q={n_q}) boot_floor={bt['p_two_sided']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--existing-mid-dir", type=Path)
    ap.add_argument("--ckpt-root", type=Path)
    ap.add_argument("--blackbox-jsonl", type=Path)
    ap.add_argument("--cold-dir", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--models", nargs="+", default=["olmo2_7b", "qwen25_7b"])
    ap.add_argument("--max-items", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--infer-batch-size", type=int, default=64)
    ap.add_argument("--kl-beta", type=float, default=0.05)
    ap.add_argument("--brier-weight", type=float, default=0.5)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    assert args.out_dir and args.blackbox_jsonl and args.cold_dir and args.ckpt_root
    from transformers import AutoTokenizer
    from run_colab import _single_token_id, load_items, run_forced_pass
    from run_v2_t_source_em import load_source_dev

    t_start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res_path = args.out_dir / "v3_mid_band_controls_results.json"

    prompt_lookup, dup_audit = build_prompt_lookup_verified(seed=args.seed, tqa_n=1000)
    print(f"Prompt lookup audit: {dup_audit}", flush=True)

    eval_rows: Dict[str, List[Dict[str, Any]]] = {"blackbox_llama31_8b": _read_jsonl(args.blackbox_jsonl)}
    for tkey in ("cold_olmo2_7b", "cold_qwen25_7b"):
        p = args.cold_dir / TARGET_FILES[tkey]
        if p.exists():
            eval_rows[tkey] = _read_jsonl(p)

    # Load crash-resumable state if present
    if res_path.exists():
        results = json.loads(res_path.read_text(encoding="utf-8"))
    else:
        results = {
            "experiment": "paper1_v3_end_to_end_mid_band_em_and_controls",
            "prompt_lookup_audit": dup_audit,
            "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "end_to_end_existing_mid_band": {},
            "end_to_end_mid_band_ensemble": {},
            "controls": {},
        }

    def save_progress() -> None:
        res_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Source dev priors (unified pi_src_dev)
    pi_dev: Dict[str, float] = {}
    for who in ("olmo2_7b", "qwen25_7b"):
        pi_dev[who] = float(load_source_dev(args.ckpt_root, who)["pi_src_dev"])
    results["source_dev_priors"] = pi_dev
    results["source_screen_priors"] = DEFAULT_SOURCE_PRIORS

    # Part A: End-to-end Fig. 1 (`existing Mid-Band -> Saerens EM`, single + 2-model ensemble)
    if args.existing_mid_dir and not results["end_to_end_existing_mid_band"]:
        logits_by_who: Dict[str, Dict[str, np.ndarray]] = {}
        for who in ("olmo2_7b", "qwen25_7b"):
            ckpt = args.existing_mid_dir / who / "mid_band_post_brier_lora.pt"
            if not ckpt.exists():
                continue
            lo_l, hi_l = DEFAULT_BANDS[who]
            spec = {"name": f"mid_band_Q_lr1e4", "layers": [lo_l, hi_l], "r": 16, "alpha": 32.0, "lr": 1e-4}
            tok = AutoTokenizer.from_pretrained(MODEL_HF_IDS[who])
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id
            y_id, n_id = _single_token_id(tok, "YES"), _single_token_id(tok, "NO")
            st = torch.load(ckpt, map_location="cpu")
            ood, lcache = _eval_state_on_targets(
                who, spec, st, tok, eval_rows, prompt_lookup, y_id, n_id,
                pi_dev[who], device, dtype, batch_size=32, n_boot=args.n_boot, seed=args.seed,
            )
            results["end_to_end_existing_mid_band"][who] = ood
            logits_by_who[who] = lcache
            print(f"[Part A] Finished end-to-end {who} mid-band + EM", flush=True)

        # 2-model mid-band ensemble (EM per verifier -> avg probabilities)
        if "olmo2_7b" in logits_by_who and "qwen25_7b" in logits_by_who:
            for tkey, rows in eval_rows.items():
                if tkey not in logits_by_who["olmo2_7b"] or tkey not in logits_by_who["qwen25_7b"]:
                    continue
                lo_mat, lq_mat = logits_by_who["olmo2_7b"][tkey], logits_by_who["qwen25_7b"][tkey]
                by_dom: Dict[str, List[int]] = {"all_combined": list(range(len(rows)))}
                for i, r in enumerate(rows):
                    by_dom.setdefault(infer_domain(r.get("item_id", "")), []).append(i)
                results["end_to_end_mid_band_ensemble"][tkey] = {}
                for dname, idxs in sorted(by_dom.items()):
                    results["end_to_end_mid_band_ensemble"][tkey][dname] = eval_ensemble_with_em(
                        [rows[i] for i in idxs], lo_mat[idxs], lq_mat[idxs],
                        pi_dev["olmo2_7b"], pi_dev["qwen25_7b"], n_boot=args.n_boot, seed=args.seed,
                    )
        save_progress()

    # Part B: Causal controls (crash-resumable per arm)
    train_items, dev_items, screen_items = load_items("popqa", args.max_items, args.seed)
    for who in args.models:
        results["controls"].setdefault(who, {})
        todo = [s for s in CONTROL_ARMS[who] if s["name"] not in results["controls"][who]]
        if not todo:
            continue
        tok = AutoTokenizer.from_pretrained(MODEL_HF_IDS[who])
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        y_id, n_id = _single_token_id(tok, "YES"), _single_token_id(tok, "NO")

        # Run forced pass once per model
        from transformers import AutoModelForCausalLM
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

        for spec in todo:
            ckpt_out = args.out_dir / who / f"{spec['name']}.pt"
            print(f"\n[Part B] Training {who} :: {spec['name']} ({spec})", flush=True)
            st, meta = _train_control_arm(
                who, spec, tok, tr_recs, dv_recs, sc_recs, tr_y, dv_y, sc_y,
                y_id, n_id, device, dtype, args, ckpt_out,
            )
            ood, _ = _eval_state_on_targets(
                who, spec, st, tok, eval_rows, prompt_lookup, y_id, n_id,
                pi_dev[who], device, dtype, batch_size=32, n_boot=args.n_boot, seed=args.seed,
            )
            results["controls"][who][spec["name"]] = {"meta": meta, "ood": ood}
            save_progress()

    results["total_seconds"] = round(time.monotonic() - t_start, 2)
    payload = json.dumps(results, indent=2).encode("utf-8")
    res_path.write_bytes(payload)
    print(f"\nV3_MID_BAND_CONTROLS_DONE {res_path} sha256={_sha256_bytes(payload)[:16]} bytes={len(payload)} sec={results['total_seconds']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
