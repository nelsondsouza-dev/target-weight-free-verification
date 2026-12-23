"""Track 3 v3.2: Zero-Tuning Bayes Utility Audit + Oracle-Free Recursive Self-Improvement.

Zero ground-truth labels on TriviaQA during candidate selection or training!
Uses Qwen2.5-7B-Instruct's own PopQA-trained `5053cf27` `post_brier_lora` verifier to
turn unlabeled TriviaQA train questions (N=1,500) into self-filtered SFT+KL and DPO
updates, then evaluates greedy pass@1 on held-out TriviaQA val (1,000) and non-cold
PopQA screen retention (800).

Never touches external sealed splits or either sealed cold domain.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from calibration import (
    Item,
    apply_platt,
    assert_no_cold_domain_leak,
    canon,
    outcome,
)
from eval_correction_v31 import (
    _attach_scores,
    _dedup_candidates,
    _free_cuda,
    _generate_pool,
    _load_cands_jsonl,
    _select_majority_vote,
    _sigmoid_np,
    paired_acc_bootstrap,
)
from eval_ood_triviaqa import (
    _COLD_WORD_RE,
    _cal_from_dict,
    _ci_and_p,
    _load_strict_lora_state,
    load_triviaqa_ood,
)
from run_colab import (
    _format_question_prompt,
    _is_cold_text,
    _make_lr_scheduler,
    _set_seed,
    _sha256_bytes,
    _sha256_file,
    _single_token_id,
    load_items,
    run_forced_pass,
    score_native_probs,
)
from trainer import inject_lora, kl_anchor_loss, set_lora_enabled, unwrap_lora

QWEN_ID = "Qwen/Qwen2.5-7B-Instruct"
TAU_U2 = 2.0 / 3.0
TAU_U1 = 0.5


def _bayes_utility_vec(y: np.ndarray, p: np.ndarray, tau: float, wrong_penalty: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Per-item utility (+1 right, -wrong_penalty wrong, 0 abstain) at fixed threshold tau."""
    act = (p >= float(tau)).astype(np.int64)
    u = np.where(act == 1, np.where(y == 1, 1.0, -float(wrong_penalty)), 0.0)
    k = int(np.sum(act))
    hits = int(np.sum((act == 1) & (y == 1)))
    wrong = k - hits
    stats = {
        "tau": round(float(tau), 4),
        "attempts": k,
        "coverage": round(k / float(len(y)), 4),
        "correct": hits,
        "wrong": wrong,
        "precision": round(hits / float(max(k, 1)), 4),
        "total_u": round(float(np.sum(u)), 1),
        "mean_u": round(float(np.mean(u)), 4),
    }
    return u, stats


def _paired_sum_bootstrap(u_cand: np.ndarray, u_base: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Dict[str, Any]:
    diff = np.asarray(u_cand, dtype=np.float64) - np.asarray(u_base, dtype=np.float64)
    n = diff.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    sums = np.sum(diff[idx], axis=1)
    pt = float(np.sum(diff))
    return {"point": round(pt, 1), **_ci_and_p(sums)}


def run_bayes_threshold_audit(ckpt_root: Path, corr_dir: Path, n_boot: int, seed: int) -> Dict[str, Any]:
    """Part 0: exact zero-tuning Bayes-optimal utility (tau=2/3 for U_2, tau=1/2 for U_1)."""
    pairs = (
        ("olmo2_7b", "qwen25_7b", corr_dir / "olmo_scored_cands.jsonl"),
        ("qwen25_7b", "olmo2_7b", corr_dir / "qwen_scored_cands.jsonl"),
    )
    out: Dict[str, Any] = {}
    for gen_k, cross_k, c_path in pairs:
        if not c_path.exists():
            continue
        cands_list = _load_cands_jsonl(c_path)
        n = len(cands_list)
        res_json = json.loads((ckpt_root / gen_k / "results.json").read_text(encoding="utf-8"))
        nll_cal = _cal_from_dict(res_json["base_controls"]["base_sum_nll"]["calibrator"])

        sel_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        # Greedy always-answer baseline (p = 1.0 -> always answers)
        g_y = np.asarray([int(cs[0]["correct"]) for cs in cands_list], dtype=np.int64)
        sel_data["greedy_always_answer"] = (g_y, np.ones(n, dtype=np.float64))
        sel_data["greedy_own_lora"] = (
            g_y,
            np.asarray([float(cs[0]["scores"][gen_k]["post_brier_lora"]["prob"]) for cs in cands_list], dtype=np.float64),
        )
        # majority_vote
        mv_res = [_select_majority_vote(cs) for cs in cands_list]
        sel_data["majority_vote"] = (
            np.asarray([int(cands_list[i][mv_res[i][0]]["correct"]) for i in range(n)], dtype=np.int64),
            np.asarray([float(mv_res[i][1]) for i in range(n)], dtype=np.float64),
        )
        # min_sum_nll
        sn_idx = [min(range(len(cs)), key=lambda j: (float(cs[j]["sum_nll"]), j)) for cs in cands_list]
        sel_data["min_sum_nll"] = (
            np.asarray([int(cands_list[i][sn_idx[i]]["correct"]) for i in range(n)], dtype=np.int64),
            apply_platt(nll_cal, [-float(cands_list[i][sn_idx[i]]["sum_nll"]) for i in range(n)]),
        )
        # Single-verifier selectors
        for sname, who, arm in (
            ("self_base_native_post", gen_k, "base_native_post_yesno"),
            ("self_post_brier_distill_nll", gen_k, "post_brier_distill_nll"),
            ("self_post_brier_lora", gen_k, "post_brier_lora"),
            ("cross_base_native_post", cross_k, "base_native_post_yesno"),
            ("cross_post_brier_lora", cross_k, "post_brier_lora"),
        ):
            idxs = [max(range(len(cs)), key=lambda j: (float(cs[j]["scores"][who][arm]["logit"]), -j)) for cs in cands_list]
            sel_data[sname] = (
                np.asarray([int(cands_list[i][idxs[i]]["correct"]) for i in range(n)], dtype=np.int64),
                np.asarray([float(cands_list[i][idxs[i]]["scores"][who][arm]["prob"]) for i in range(n)], dtype=np.float64),
            )
        # ensemble_post_brier_lora
        ens_idx = [
            max(
                range(len(cs)),
                key=lambda j: (
                    0.5 * float(cs[j]["scores"][gen_k]["post_brier_lora"]["prob"])
                    + 0.5 * float(cs[j]["scores"][cross_k]["post_brier_lora"]["prob"]),
                    -j,
                ),
            )
            for cs in cands_list
        ]
        sel_data["ensemble_post_brier_lora"] = (
            np.asarray([int(cands_list[i][ens_idx[i]]["correct"]) for i in range(n)], dtype=np.int64),
            np.asarray([
                0.5 * float(cands_list[i][ens_idx[i]]["scores"][gen_k]["post_brier_lora"]["prob"])
                + 0.5 * float(cands_list[i][ens_idx[i]]["scores"][cross_k]["post_brier_lora"]["prob"])
                for i in range(n)
            ], dtype=np.float64),
        )

        u2_vecs: Dict[str, np.ndarray] = {}
        u1_vecs: Dict[str, np.ndarray] = {}
        u2_stats: Dict[str, Any] = {}
        u1_stats: Dict[str, Any] = {}
        for sname, (sy, sp) in sel_data.items():
            u2_vecs[sname], u2_stats[sname] = _bayes_utility_vec(sy, sp, TAU_U2, wrong_penalty=2.0)
            u1_vecs[sname], u1_stats[sname] = _bayes_utility_vec(sy, sp, TAU_U1, wrong_penalty=1.0)

        comparators = (
            "greedy_always_answer",
            "majority_vote",
            "min_sum_nll",
            "self_base_native_post",
            "self_post_brier_distill_nll",
        )
        u2_boot: Dict[str, Any] = {}
        u1_boot: Dict[str, Any] = {}
        for cand_name in ("self_post_brier_lora", "cross_post_brier_lora", "ensemble_post_brier_lora"):
            for bname in comparators:
                u2_boot[f"{cand_name}_vs_{bname}"] = _paired_sum_bootstrap(u2_vecs[cand_name], u2_vecs[bname], n_boot, seed)
                u1_boot[f"{cand_name}_vs_{bname}"] = _paired_sum_bootstrap(u1_vecs[cand_name], u1_vecs[bname], n_boot, seed)

        out[gen_k] = {
            "n": n,
            "u2_at_two_thirds": u2_stats,
            "u1_at_half": u1_stats,
            "u2_bootstrap": u2_boot,
            "u1_bootstrap": u1_boot,
        }
    return out


def load_disjoint_triviaqa_train(
    val_items: Sequence[Item],
    n_train: int = 1500,
    seed: int = 123,
) -> Tuple[List[Item], Dict[str, Tuple[str, Tuple[str, ...]]], Dict[str, Any]]:
    """Load N unlabeled TriviaQA train prompts strictly disjoint from val_items and cold domains."""
    from datasets import load_dataset  # lazy import

    val_ids = {it.item_id for it in val_items}
    val_qs = {canon(it.prompt) for it in val_items}

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
    clean_rows: List[Tuple[str, str, str, Tuple[str, ...]]] = []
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
        if _is_cold_text(check_text) or _COLD_WORD_RE.search(check_text):
            skipped_cold += 1
            continue
        prompt = f"{q} Answer with only the short name or entity."
        if qid in val_ids or canon(prompt) in val_qs:
            skipped_overlap += 1
            continue
        clean_rows.append((qid, prompt, gold, aliases))

    rng = np.random.default_rng(seed)
    picked = sorted(rng.choice(len(clean_rows), size=min(n_train, len(clean_rows)), replace=False).tolist())

    unlabeled_items: List[Item] = []
    diag_gold_map: Dict[str, Tuple[str, Tuple[str, ...]]] = {}
    for i in picked:
        qid, prompt, gold, aliases = clean_rows[i]
        # STRICT ZERO-ORACLE: gold="" and aliases=() for all generation, selection & training!
        unlabeled_items.append(
            Item(
                item_id=qid,
                domain="triviaqa_train_unlabeled",
                person="",
                title=prompt[:80],
                prompt=prompt,
                gold="",
                aliases=(),
            )
        )
        diag_gold_map[qid] = (gold, aliases)

    assert_no_cold_domain_leak(unlabeled_items)
    meta = {
        "raw_rows": int(len(ds)),
        "skipped_empty": int(skipped_empty),
        "skipped_cold": int(skipped_cold),
        "skipped_val_overlap": int(skipped_overlap),
        "clean_pool": int(len(clean_rows)),
        "sampled": int(len(unlabeled_items)),
        "seed": int(seed),
    }
    print(
        f"Loaded {len(unlabeled_items)} strictly disjoint unlabeled TriviaQA train prompts "
        f"(pool={len(clean_rows)}, skipped_cold={skipped_cold}, skipped_overlap={skipped_overlap}).",
        flush=True,
    )
    return unlabeled_items, diag_gold_map, meta


def _encode_prompt_completion(
    tokenizer: Any,
    prompt_text: str,
    ans_text: str,
    use_chat: bool = True,
) -> Tuple[List[int], int, int]:
    """Return (full_ids, prompt_len, comp_len) for completion = ans_ids + [eos_id]."""
    add_sp = not (use_chat and hasattr(tokenizer, "apply_chat_template"))
    p_ids = tokenizer.encode(prompt_text, add_special_tokens=add_sp)
    p_plus_a = tokenizer.encode(prompt_text + ans_text, add_special_tokens=add_sp)
    if len(p_plus_a) > len(p_ids) and p_plus_a[: len(p_ids)] == p_ids:
        a_ids = p_plus_a[len(p_ids) :]
    else:
        a_ids = tokenizer.encode(ans_text, add_special_tokens=False)
    if not a_ids:
        a_ids = tokenizer.encode(" ", add_special_tokens=False)
    eos_id = tokenizer.eos_token_id
    comp_ids = a_ids + ([int(eos_id)] if eos_id is not None else [])
    return p_ids + comp_ids, len(p_ids), len(comp_ids)


def _pad_seqs(
    seqs: Sequence[List[int]],
    pad_id: int,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    padded = [s + [pad_id] * (max_len - len(s)) for s in seqs]
    masks = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]
    return (
        torch.tensor(padded, dtype=torch.long, device=device),
        torch.tensor(masks, dtype=torch.long, device=device),
    )


def seq_completion_logprob_stats(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    prompt_lens: Sequence[int],
    comp_lens: Sequence[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (per_row_sum_lp, per_row_mean_lp) over completion spans in float32."""
    log_p = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    target = input_ids[:, 1:]
    gathered = log_p.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    sums: List[torch.Tensor] = []
    means: List[torch.Tensor] = []
    for i, (pl, cl) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        start = max(0, pl - 1)
        end = start + max(1, cl)
        span = gathered[i, start:end]
        sums.append(span.sum())
        means.append(span.mean())
    return torch.stack(sums), torch.stack(means)


def _lm_logits(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    return model(input_ids=input_ids, attention_mask=attention_mask).logits


def sft_kl_step(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    prompt_lens: Sequence[int],
    comp_lens: Sequence[int],
    kl_beta: float = 0.1,
) -> Dict[str, float]:
    """KL-anchored SFT step using in-place LoRA toggle as frozen reference."""
    with torch.no_grad():
        model.eval()
        set_lora_enabled(model, False)
        try:
            ref_logits = _lm_logits(model, input_ids, attn_mask)
        finally:
            set_lora_enabled(model, True)
    model.train()
    opt.zero_grad(set_to_none=True)
    cur_logits = _lm_logits(model, input_ids, attn_mask)
    _, mean_lp = seq_completion_logprob_stats(cur_logits, input_ids, prompt_lens, comp_lens)
    sft_loss = -mean_lp.mean()
    kl_loss = kl_anchor_loss(cur_logits, ref_logits, input_ids, prompt_lens, comp_lens)
    total = sft_loss + float(kl_beta) * kl_loss
    assert torch.isfinite(total), f"Non-finite SFT+KL loss: {total}"
    total.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    opt.step()
    return {"loss": float(total.item()), "sft_loss": float(sft_loss.item()), "kl_loss": float(kl_loss.item())}


def dpo_step(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    prompt_lens: Sequence[int],
    comp_lens: Sequence[int],
    beta: float = 0.1,
) -> Dict[str, float]:
    """Standard DPO step on concatenated [chosen_0..B-1, rejected_0..B-1] batch."""
    bsz = input_ids.size(0) // 2
    with torch.no_grad():
        model.eval()
        set_lora_enabled(model, False)
        try:
            ref_logits = _lm_logits(model, input_ids, attn_mask)
            ref_sum, _ = seq_completion_logprob_stats(ref_logits, input_ids, prompt_lens, comp_lens)
        finally:
            set_lora_enabled(model, True)
    model.train()
    opt.zero_grad(set_to_none=True)
    cur_logits = _lm_logits(model, input_ids, attn_mask)
    pol_sum, _ = seq_completion_logprob_stats(cur_logits, input_ids, prompt_lens, comp_lens)

    pol_c, pol_r = pol_sum[:bsz], pol_sum[bsz:]
    ref_c, ref_r = ref_sum[:bsz], ref_sum[bsz:]
    margin = float(beta) * ((pol_c - ref_c) - (pol_r - ref_r))
    loss = -F.logsigmoid(margin).mean()
    assert torch.isfinite(loss), f"Non-finite DPO loss: {loss}"
    loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    opt.step()
    return {
        "loss": float(loss.item()),
        "mean_margin": float(margin.mean().item()),
        "acc_margin_gt0": float((margin > 0.0).float().mean().item()),
    }


def _train_and_eval_arm(
    base_model: nn.Module,
    tokenizer: Any,
    arm_name: str,
    kind: str,
    dataset: Sequence[Tuple[Any, ...]],
    val_items: Sequence[Item],
    popqa_screen: Sequence[Item],
    device: str,
    use_chat: bool,
    lora_r: int,
    lora_alpha: float,
    lr: float,
    batch_size: int,
    dpo_beta: float,
    kl_beta: float,
    infer_batch_size: int,
    out_dir: Path,
    seed: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    _set_seed(seed)
    t0 = time.monotonic()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    params = inject_lora(base_model, r=lora_r, alpha=lora_alpha)
    if hasattr(base_model.config, "use_cache"):
        base_model.config.use_cache = False
    opt = torch.optim.AdamW(params, lr=lr)
    eff_bs = batch_size if kind == "sft" else max(2, batch_size // 2)
    steps = max(1, (len(dataset) + eff_bs - 1) // eff_bs)
    sched = _make_lr_scheduler(opt, steps)

    perm = np.random.permutation(len(dataset))
    logs: List[Dict[str, float]] = []
    for start in range(0, len(perm), eff_bs):
        chunk = [dataset[int(i)] for i in perm[start : start + eff_bs]]
        if kind == "sft":
            seqs, pls, cls = [], [], []
            for p_text, ans_text in chunk:
                full, pl, cl = _encode_prompt_completion(tokenizer, p_text, ans_text, use_chat=use_chat)
                seqs.append(full)
                pls.append(pl)
                cls.append(cl)
            inp, mask = _pad_seqs(seqs, pad_id, device)
            info = sft_kl_step(base_model, opt, inp, mask, pls, cls, kl_beta=kl_beta)
        else:
            c_seqs, c_pls, c_cls = [], [], []
            r_seqs, r_pls, r_cls = [], [], []
            for p_text, chosen_text, rej_text in chunk:
                fc, plc, clc = _encode_prompt_completion(tokenizer, p_text, chosen_text, use_chat=use_chat)
                fr, plr, clr = _encode_prompt_completion(tokenizer, p_text, rej_text, use_chat=use_chat)
                c_seqs.append(fc); c_pls.append(plc); c_cls.append(clc)
                r_seqs.append(fr); r_pls.append(plr); r_cls.append(clr)
            inp, mask = _pad_seqs(c_seqs + r_seqs, pad_id, device)
            info = dpo_step(base_model, opt, inp, mask, c_pls + r_pls, c_cls + r_cls, beta=dpo_beta)
        sched.step()
        logs.append(info)

    # Save LoRA adapter
    lora_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items() if "lora_" in k}
    torch.save(lora_sd, out_dir / f"{arm_name}_lora.pt")

    # Eval greedy pass@1 on held-out TriviaQA val & PopQA screen retention
    base_model.eval()
    if hasattr(base_model.config, "use_cache"):
        base_model.config.use_cache = True
    val_recs = run_forced_pass(base_model, tokenizer, val_items, device, batch_size=infer_batch_size, use_chat_template=use_chat)
    pop_recs = run_forced_pass(base_model, tokenizer, popqa_screen, device, batch_size=infer_batch_size, use_chat_template=use_chat)

    unwrap_lora(base_model)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    del opt, sched, params, lora_sd
    _free_cuda()

    meta = {
        "arm": arm_name,
        "kind": kind,
        "n_examples": int(len(dataset)),
        "train_steps": int(len(logs)),
        "eff_batch_size": int(eff_bs),
        "mean_loss": round(float(np.mean([x["loss"] for x in logs])), 5),
        "final_metrics": {k: round(v, 5) for k, v in logs[-1].items()},
        "triviaqa_val_acc": round(float(np.mean([r["correct"] for r in val_recs])), 4),
        "popqa_screen_acc": round(float(np.mean([r["correct"] for r in pop_recs])), 4),
        "seconds": round(time.monotonic() - t0, 2),
    }
    print(
        f"  [{arm_name}] n={meta['n_examples']} steps={meta['train_steps']} loss={meta['mean_loss']:.4f} "
        f"| triviaqa_val={meta['triviaqa_val_acc']:.4f} popqa_scr={meta['popqa_screen_acc']:.4f} ({meta['seconds']:.1f}s)",
        flush=True,
    )
    return meta, val_recs, pop_recs


def _diag_pair_stats(
    rows: Sequence[Tuple[Any, ...]],
    diag_map: Dict[str, Tuple[str, Tuple[str, ...]]],
    item_ids: Sequence[str],
    kind: str,
) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    c_hits = 0
    r_hits = 0
    c_gt_r = 0
    for qid, row in zip(item_ids, rows):
        gold, aliases = diag_map[qid]
        ch_ok = int(outcome((row[1], 1), gold, aliases=aliases) == "correct")
        c_hits += ch_ok
        if kind == "dpo":
            rj_ok = int(outcome((row[2], 1), gold, aliases=aliases) == "correct")
            r_hits += rj_ok
            if ch_ok > rj_ok:
                c_gt_r += 1
    out: Dict[str, Any] = {"n": len(rows), "chosen_acc": round(c_hits / float(len(rows)), 4)}
    if kind == "dpo":
        out["rejected_acc"] = round(r_hits / float(len(rows)), 4)
        out["pct_chosen_strictly_better"] = round(c_gt_r / float(len(rows)), 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 3 v3.2 Bayes Utility + Oracle-Free RSI on Qwen2.5-7B")
    parser.add_argument("--ckpt-root", required=True)
    parser.add_argument("--corr-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-unlabeled", type=int, default=1500)
    parser.add_argument("--k-cands", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--kl-beta", type=float, default=0.1)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--score-batch-size", type=int, default=16)
    parser.add_argument("--infer-batch-size", type=int, default=64)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy import

    t0 = time.monotonic()
    _set_seed(args.seed)
    ckpt_root = Path(args.ckpt_root)
    qwen_ckpt = ckpt_root / "qwen25_7b"
    corr_dir = Path(args.corr_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Part 0: Zero-tuning Bayes-optimal selective utility audit
    print("=== Part 0: Zero-Tuning Bayes Threshold Audit (tau=2/3 for U_2, tau=1/2 for U_1) ===", flush=True)
    bayes_audit = run_bayes_threshold_audit(ckpt_root, corr_dir, n_boot=args.n_boot, seed=args.seed)
    for pk, pv in bayes_audit.items():
        print(f"  --- {pk} (n={pv['n']}) ---", flush=True)
        for sname in ("greedy_always_answer", "majority_vote", "min_sum_nll", "self_base_native_post", "self_post_brier_distill_nll", "self_post_brier_lora", "cross_base_native_post", "cross_post_brier_lora", "ensemble_post_brier_lora"):
            u2 = pv["u2_at_two_thirds"][sname]
            u1 = pv["u1_at_half"][sname]
            print(
                f"    {sname:28s} | U2@2/3={u2['total_u']:+6.1f} (cov={u2['coverage']:.3f}, prec={u2['precision']:.3f}) "
                f"| U1@1/2={u1['total_u']:+6.1f} (cov={u1['coverage']:.3f}, prec={u1['precision']:.3f})",
                flush=True,
            )

    # Part 1: Load held-out eval sets & strictly disjoint unlabeled TriviaQA train pool
    val_items, val_meta = load_triviaqa_ood(1000, seed=42)
    _, _, popqa_screen = load_items("popqa", 4000, 42)
    unlabeled_items, diag_gold_map, tr_meta = load_disjoint_triviaqa_train(val_items, n_train=args.n_unlabeled, seed=123)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    qwen_res = json.loads((qwen_ckpt / "results.json").read_text(encoding="utf-8"))
    qcfg = qwen_res["config"]
    use_chat = bool(qcfg.get("chat_template", True))
    lora_r = int(qcfg.get("lora_r", 16))
    lora_alpha = float(qcfg.get("lora_alpha", 32.0))

    tokenizer = AutoTokenizer.from_pretrained(QWEN_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    yes_id = _single_token_id(tokenizer, "YES")
    no_id = _single_token_id(tokenizer, "NO")

    base_model = AutoModelForCausalLM.from_pretrained(QWEN_ID, torch_dtype=dtype).to(device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    print(f"Loaded {QWEN_ID} on {device} ({dtype}) | chat={use_chat} lora=({lora_r},{lora_alpha})", flush=True)

    # Frozen base eval on held-out TriviaQA val + PopQA screen
    base_val_recs = run_forced_pass(base_model, tokenizer, val_items, device, batch_size=args.infer_batch_size, use_chat_template=use_chat)
    base_pop_recs = run_forced_pass(base_model, tokenizer, popqa_screen, device, batch_size=args.infer_batch_size, use_chat_template=use_chat)
    base_val_y = np.asarray([int(r["correct"]) for r in base_val_recs], dtype=np.int64)
    base_pop_y = np.asarray([int(r["correct"]) for r in base_pop_recs], dtype=np.int64)
    print(f"  [frozen_base] triviaqa_val={np.mean(base_val_y):.4f} popqa_scr={np.mean(base_pop_y):.4f}", flush=True)

    # Part 2: Generate K=8 unlabeled pool & score with base_native_post_yesno + post_brier_lora
    print(f"=== Part 2: Generate K={args.k_cands} unlabeled pool ({len(unlabeled_items)} prompts) ===", flush=True)
    pool = _generate_pool(
        base_model, tokenizer, unlabeled_items, device,
        k_cands=args.k_cands, temperature=args.temperature, top_p=args.top_p,
        batch_size=args.infer_batch_size, use_chat=use_chat, seed=args.seed + 2000, tag="qwen_unlabeled",
    )
    uniq_keys, lookup = _dedup_candidates(pool)
    prompt_cache: Dict[int, str] = {}
    score_recs: List[Dict[str, Any]] = []
    for item_idx, text in uniq_keys:
        if item_idx not in prompt_cache:
            prompt_cache[item_idx] = _format_question_prompt(tokenizer, unlabeled_items[item_idx].prompt, use_chat)
        score_recs.append({
            "raw_prompt": unlabeled_items[item_idx].prompt.strip(),
            "prompt_text": prompt_cache[item_idx],
            "text": text,
        })

    # Score with uncalibrated base_native_post_yesno
    _, base_logits = score_native_probs(
        base_model, tokenizer, score_recs, yes_id, no_id, True, device,
        batch_size=args.score_batch_size, return_logits=True, use_chat_template=use_chat,
    )
    # Score with PopQA-trained post_brier_lora
    inject_lora(base_model, r=lora_r, alpha=lora_alpha)
    _load_strict_lora_state(base_model, qwen_ckpt / "post_brier_lora_lora.pt", device)
    base_model.eval()
    if hasattr(base_model.config, "use_cache"):
        base_model.config.use_cache = True
    _, lora_logits = score_native_probs(
        base_model, tokenizer, score_recs, yes_id, no_id, True, device,
        batch_size=args.score_batch_size, return_logits=True, use_chat_template=use_chat,
    )
    unwrap_lora(base_model)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    _free_cuda()

    lora_probs = _sigmoid_np(lora_logits)
    print(f"  Scored {len(uniq_keys)} unique unlabeled candidates with base + post_brier_lora.", flush=True)

    # Build 4 strictly ZERO-ORACLE datasets from identical pool
    ds_maj: List[Tuple[str, str]] = []; ids_maj: List[str] = []
    ds_vsft: List[Tuple[str, str]] = []; ids_vsft: List[str] = []
    ds_bdpo: List[Tuple[str, str, str]] = []; ids_bdpo: List[str] = []
    ds_vdpo: List[Tuple[str, str, str]] = []; ids_vdpo: List[str] = []

    for i, (it, cs) in enumerate(zip(unlabeled_items, pool)):
        pt = prompt_cache[i]
        # 1. majority_sft
        mv_idx, mv_frac = _select_majority_vote(cs)
        mv_txt = str(cs[mv_idx]["text"]).strip()
        if mv_frac >= 0.50 and mv_txt:
            ds_maj.append((pt, mv_txt)); ids_maj.append(it.item_id)

        # Lookup verifier scores per candidate
        b_l = [float(base_logits[lookup[(i, str(c["text"]))]]) for c in cs]
        v_p = [float(lora_probs[lookup[(i, str(c["text"]))]]) for c in cs]

        # 2. verifier_sft (P_lora >= 0.65)
        best_v = max(range(len(cs)), key=lambda j: (v_p[j], -j))
        worst_v = min(range(len(cs)), key=lambda j: (v_p[j], j))
        bv_txt = str(cs[best_v]["text"]).strip()
        wv_txt = str(cs[worst_v]["text"]).strip()
        if v_p[best_v] >= 0.65 and bv_txt:
            ds_vsft.append((pt, bv_txt)); ids_vsft.append(it.item_id)

        # 3. verifier_dpo (delta P_lora >= 0.30, distinct canon)
        if bv_txt and wv_txt and canon(bv_txt) != canon(wv_txt) and (v_p[best_v] - v_p[worst_v]) >= 0.30:
            ds_vdpo.append((pt, bv_txt, wv_txt)); ids_vdpo.append(it.item_id)

        # 4. base_yesno_dpo (delta logit_base >= 1.5, distinct canon)
        best_b = max(range(len(cs)), key=lambda j: (b_l[j], -j))
        worst_b = min(range(len(cs)), key=lambda j: (b_l[j], j))
        bb_txt = str(cs[best_b]["text"]).strip()
        wb_txt = str(cs[worst_b]["text"]).strip()
        if bb_txt and wb_txt and canon(bb_txt) != canon(wb_txt) and (b_l[best_b] - b_l[worst_b]) >= 1.5:
            ds_bdpo.append((pt, bb_txt, wb_txt)); ids_bdpo.append(it.item_id)

    diag_stats = {
        "majority_sft": _diag_pair_stats(ds_maj, diag_gold_map, ids_maj, "sft"),
        "verifier_sft": _diag_pair_stats(ds_vsft, diag_gold_map, ids_vsft, "sft"),
        "base_yesno_dpo": _diag_pair_stats(ds_bdpo, diag_gold_map, ids_bdpo, "dpo"),
        "verifier_dpo": _diag_pair_stats(ds_vdpo, diag_gold_map, ids_vdpo, "dpo"),
    }
    print("=== Zero-Oracle Dataset Counts (post-hoc diag acc) ===", flush=True)
    for k, st in diag_stats.items():
        print(f"  {k:16s}: {st}", flush=True)

    if len(ds_vdpo) < 100:
        print(f"INSUFFICIENT_DPO_PAIRS verifier_dpo={len(ds_vdpo)} < 100", flush=True)
        out_obj = {
            "status": "INSUFFICIENT_DPO_PAIRS",
            "config": vars(args),
            "bayes_threshold_audit": bayes_audit,
            "train_meta": tr_meta,
            "dataset_diag_stats": diag_stats,
        }
        (out_dir / "rsi_results.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
        return

    # Part 3 & 4: Train & evaluate all 4 arms
    print("=== Part 3 & 4: Training 4 RSI LoRA Arms & Evaluating Held-Out Splits ===", flush=True)
    arm_specs = (
        ("arm_majority_sft", "sft", ds_maj),
        ("arm_verifier_sft", "sft", ds_vsft),
        ("arm_base_yesno_dpo", "dpo", ds_bdpo),
        ("arm_verifier_dpo", "dpo", ds_vdpo),
    )
    arm_results: Dict[str, Any] = {}
    val_y_by_arm: Dict[str, np.ndarray] = {"frozen_base": base_val_y}
    pop_y_by_arm: Dict[str, np.ndarray] = {"frozen_base": base_pop_y}
    val_rows: List[Dict[str, Any]] = [
        {
            "item_id": r["item_id"],
            "gold": r["gold"],
            "frozen_text": r["text"],
            "frozen_correct": int(r["correct"]),
            "arms": {},
        }
        for r in base_val_recs
    ]

    for arm_name, kind, ds_arm in arm_specs:
        meta, v_recs, p_recs = _train_and_eval_arm(
            base_model, tokenizer, arm_name, kind, ds_arm,
            val_items, popqa_screen, device, use_chat,
            lora_r, lora_alpha, args.lr, args.batch_size,
            args.dpo_beta, args.kl_beta, args.infer_batch_size,
            out_dir, args.seed,
        )
        vy = np.asarray([int(r["correct"]) for r in v_recs], dtype=np.int64)
        py = np.asarray([int(r["correct"]) for r in p_recs], dtype=np.int64)
        val_y_by_arm[arm_name] = vy
        pop_y_by_arm[arm_name] = py
        meta["triviaqa_vs_base"] = paired_acc_bootstrap(vy, base_val_y, n_boot=args.n_boot, seed=args.seed)
        meta["popqa_vs_base"] = paired_acc_bootstrap(py, base_pop_y, n_boot=args.n_boot, seed=args.seed)
        arm_results[arm_name] = meta
        for i, r in enumerate(v_recs):
            val_rows[i]["arms"][arm_name] = {"text": r["text"], "correct": int(r["correct"])}

    # Head-to-head bootstrap comparisons
    head_to_head: Dict[str, Any] = {}
    for cand, ref in (
        ("arm_verifier_sft", "arm_majority_sft"),
        ("arm_verifier_dpo", "arm_majority_sft"),
        ("arm_verifier_dpo", "arm_base_yesno_dpo"),
        ("arm_verifier_dpo", "arm_verifier_sft"),
    ):
        head_to_head[f"{cand}_vs_{ref}"] = paired_acc_bootstrap(
            val_y_by_arm[cand], val_y_by_arm[ref], n_boot=args.n_boot, seed=args.seed
        )

    print("=== RSI Held-Out Summary (TriviaQA val n=1,000 | PopQA scr n=800) ===", flush=True)
    for k, m in arm_results.items():
        tb = m["triviaqa_vs_base"]
        pb = m["popqa_vs_base"]
        print(
            f"  {k:20s}: tqa={m['triviaqa_val_acc']:.4f} ({tb['delta_acc_pp']:+.2f}pp {tb['ci95_pp']} p={tb['p_two_sided']:.4f}, "
            f"fix={tb['fixes_vs_base']} harm={tb['harms_vs_base']}) | popqa={m['popqa_screen_acc']:.4f} ({pb['delta_acc_pp']:+.2f}pp p={pb['p_two_sided']:.4f})",
            flush=True,
        )
    for k, bt in head_to_head.items():
        print(f"  H2H {k:40s}: {bt['delta_acc_pp']:+.2f}pp {bt['ci95_pp']} p={bt['p_two_sided']:.4f}", flush=True)

    (out_dir / "rsi_val_items.jsonl").write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")
    out_obj: Dict[str, Any] = {
        "status": "OK",
        "config": vars(args),
        "val_meta": val_meta,
        "train_meta": tr_meta,
        "bayes_threshold_audit": bayes_audit,
        "dataset_diag_stats": diag_stats,
        "frozen_base": {
            "triviaqa_val_acc": round(float(np.mean(base_val_y)), 4),
            "popqa_screen_acc": round(float(np.mean(base_pop_y)), 4),
        },
        "arms": arm_results,
        "head_to_head_triviaqa": head_to_head,
        "total_seconds": round(time.monotonic() - t0, 2),
    }
    res_bytes = json.dumps(out_obj, indent=2, sort_keys=True).encode("utf-8")
    res_path = out_dir / "rsi_results.json"
    res_path.write_bytes(res_bytes)

    manifest_lines = [
        f"{_sha256_file(p)}  {p.name}"
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (out_dir / "SHA256SUMS").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"TRACK3_RSI_DONE {res_path} sha256={_sha256_bytes(res_bytes)[:16]} seconds={out_obj['total_seconds']}", flush=True)


if __name__ == "__main__":
    main()
