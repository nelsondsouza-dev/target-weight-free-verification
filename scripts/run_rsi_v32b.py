"""Track 3 v3.2b: Matched-Step Oracle-Free DPO Recursive Self-Improvement.

Scales the unlabeled TriviaQA train pool from N=1,500 -> N=3,000 (strictly disjoint
from TriviaQA val and both sealed cold domains) and trains 4 clean, unconfounded
DPO LoRA arms for 2 epochs (lr=1.5e-4, dpo_beta=0.2, eff_bs=8 pairs/step) with
per-epoch evaluation on held-out TriviaQA val (1,000) and PopQA screen (800):
  1. arm_base_yesno_dpo_full    (delta raw YES/NO logit >= 1.5)
  2. arm_verifier_dpo_p20       (delta P_lora >= 0.20)
  3. arm_verifier_dpo_p30       (delta P_lora >= 0.30)
  4. arm_base_yesno_dpo_matched (exact step-count subsample matching p30!)

Never touches external sealed splits or either sealed cold domain.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from calibration import Item, canon
from eval_correction_v31 import (
    _dedup_candidates,
    _free_cuda,
    _generate_pool,
    _sigmoid_np,
    paired_acc_bootstrap,
)
from eval_ood_triviaqa import _load_strict_lora_state, load_triviaqa_ood
from run_colab import (
    _format_question_prompt,
    _make_lr_scheduler,
    _set_seed,
    _sha256_bytes,
    _sha256_file,
    _single_token_id,
    load_items,
    run_forced_pass,
    score_native_probs,
)
from run_rsi_v32 import (
    QWEN_ID,
    _diag_pair_stats,
    _encode_prompt_completion,
    _pad_seqs,
    dpo_step,
    load_disjoint_triviaqa_train,
)
from trainer import inject_lora, unwrap_lora


def _train_dpo_2ep(
    base_model: nn.Module,
    tokenizer: Any,
    arm_name: str,
    dataset: Sequence[Tuple[str, str, str]],
    val_items: Sequence[Item],
    popqa_screen: Sequence[Item],
    base_val_y: np.ndarray,
    base_pop_y: np.ndarray,
    device: str,
    use_chat: bool,
    lora_r: int,
    lora_alpha: float,
    epochs: int,
    lr: float,
    eff_bs: int,
    dpo_beta: float,
    infer_batch_size: int,
    n_boot: int,
    out_dir: Path,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[int, np.ndarray], Dict[int, List[Dict[str, Any]]]]:
    _set_seed(seed)
    t0 = time.monotonic()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    params = inject_lora(base_model, r=lora_r, alpha=lora_alpha)
    opt = torch.optim.AdamW(params, lr=lr)
    steps_per_ep = max(1, (len(dataset) + eff_bs - 1) // eff_bs)
    total_steps = steps_per_ep * epochs
    sched = _make_lr_scheduler(opt, total_steps)

    by_epoch: List[Dict[str, Any]] = []
    val_y_by_ep: Dict[int, np.ndarray] = {}
    val_recs_by_ep: Dict[int, List[Dict[str, Any]]] = {}

    for ep in range(1, epochs + 1):
        if hasattr(base_model.config, "use_cache"):
            base_model.config.use_cache = False
        perm = np.random.permutation(len(dataset))
        ep_logs: List[Dict[str, float]] = []
        for start in range(0, len(perm), eff_bs):
            chunk = [dataset[int(i)] for i in perm[start : start + eff_bs]]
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
            ep_logs.append(info)

        # Eval greedy pass@1 on held-out TriviaQA val & PopQA screen retention
        base_model.eval()
        if hasattr(base_model.config, "use_cache"):
            base_model.config.use_cache = True
        v_recs = run_forced_pass(base_model, tokenizer, val_items, device, batch_size=infer_batch_size, use_chat_template=use_chat)
        p_recs = run_forced_pass(base_model, tokenizer, popqa_screen, device, batch_size=infer_batch_size, use_chat_template=use_chat)
        vy = np.asarray([int(r["correct"]) for r in v_recs], dtype=np.int64)
        py = np.asarray([int(r["correct"]) for r in p_recs], dtype=np.int64)
        val_y_by_ep[ep] = vy
        val_recs_by_ep[ep] = v_recs

        t_bt = paired_acc_bootstrap(vy, base_val_y, n_boot=n_boot, seed=seed)
        p_bt = paired_acc_bootstrap(py, base_pop_y, n_boot=n_boot, seed=seed)
        ep_entry = {
            "epoch": ep,
            "steps": len(ep_logs),
            "mean_loss": round(float(np.mean([x["loss"] for x in ep_logs])), 5),
            "final_loss": round(float(ep_logs[-1]["loss"]), 5),
            "mean_margin": round(float(np.mean([x["mean_margin"] for x in ep_logs])), 5),
            "final_margin": round(float(ep_logs[-1]["mean_margin"]), 5),
            "final_acc_margin_gt0": round(float(ep_logs[-1]["acc_margin_gt0"]), 4),
            "triviaqa_val_acc": round(float(np.mean(vy)), 4),
            "triviaqa_vs_base": t_bt,
            "popqa_screen_acc": round(float(np.mean(py)), 4),
            "popqa_vs_base": p_bt,
        }
        by_epoch.append(ep_entry)
        print(
            f"  [{arm_name} ep{ep}/{epochs}] loss={ep_entry['mean_loss']:.4f}(fin={ep_entry['final_loss']:.4f}) "
            f"m={ep_entry['final_margin']:+.3f}(acc={ep_entry['final_acc_margin_gt0']:.2f}) | "
            f"tqa={ep_entry['triviaqa_val_acc']:.4f} ({t_bt['delta_acc_pp']:+.2f}pp {t_bt['ci95_pp']} p={t_bt['p_two_sided']:.4f}, "
            f"fix={t_bt['fixes_vs_base']} harm={t_bt['harms_vs_base']}) | "
            f"popqa={ep_entry['popqa_screen_acc']:.4f} ({p_bt['delta_acc_pp']:+.2f}pp p={p_bt['p_two_sided']:.4f})",
            flush=True,
        )

    # Save ep2 adapter weights
    lora_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items() if "lora_" in k}
    torch.save(lora_sd, out_dir / f"{arm_name}_ep{epochs}_lora.pt")
    unwrap_lora(base_model)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    del opt, sched, params, lora_sd
    _free_cuda()

    return {
        "arm": arm_name,
        "n_pairs": int(len(dataset)),
        "total_steps": int(total_steps),
        "eff_bs_pairs": int(eff_bs),
        "by_epoch": by_epoch,
        "seconds": round(time.monotonic() - t0, 2),
    }, val_y_by_ep, val_recs_by_ep


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 3 v3.2b Matched-Step Oracle-Free DPO RSI")
    parser.add_argument("--ckpt-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-unlabeled", type=int, default=3000)
    parser.add_argument("--k-cands", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--dpo-beta", type=float, default=0.2)
    parser.add_argument("--eff-bs", type=int, default=8)
    parser.add_argument("--score-batch-size", type=int, default=16)
    parser.add_argument("--infer-batch-size", type=int, default=128)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy import

    t0 = time.monotonic()
    _set_seed(args.seed)
    ckpt_root = Path(args.ckpt_root)
    qwen_ckpt = ckpt_root / "qwen25_7b"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_items, val_meta = load_triviaqa_ood(1000, seed=42)
    _, _, popqa_screen = load_items("popqa", 4000, 42)
    unlabeled_items, diag_gold_map, tr_meta = load_disjoint_triviaqa_train(val_items, n_train=args.n_unlabeled, seed=123)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    qcfg = json.loads((qwen_ckpt / "results.json").read_text(encoding="utf-8"))["config"]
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

    # Frozen base eval
    base_val_recs = run_forced_pass(base_model, tokenizer, val_items, device, batch_size=args.infer_batch_size, use_chat_template=use_chat)
    base_pop_recs = run_forced_pass(base_model, tokenizer, popqa_screen, device, batch_size=args.infer_batch_size, use_chat_template=use_chat)
    base_val_y = np.asarray([int(r["correct"]) for r in base_val_recs], dtype=np.int64)
    base_pop_y = np.asarray([int(r["correct"]) for r in base_pop_recs], dtype=np.int64)
    print(f"  [frozen_base] triviaqa_val={np.mean(base_val_y):.4f} popqa_scr={np.mean(base_pop_y):.4f}", flush=True)

    # Generate K=8 unlabeled pool
    print(f"=== Generate K={args.k_cands} unlabeled pool ({len(unlabeled_items)} prompts, bs={args.infer_batch_size}) ===", flush=True)
    pool = _generate_pool(
        base_model, tokenizer, unlabeled_items, device,
        k_cands=args.k_cands, temperature=args.temperature, top_p=args.top_p,
        batch_size=args.infer_batch_size, use_chat=use_chat, seed=args.seed + 3000, tag="qwen_unlabeled_3k",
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

    # Score with uncalibrated base YES/NO + PopQA-trained post_brier_lora
    _, base_logits = score_native_probs(
        base_model, tokenizer, score_recs, yes_id, no_id, True, device,
        batch_size=args.score_batch_size, return_logits=True, use_chat_template=use_chat,
    )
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
    print(f"  Scored {len(uniq_keys)} unique unlabeled candidates.", flush=True)

    # Build 4 strictly ZERO-ORACLE DPO datasets
    ds_bfull: List[Tuple[str, str, str]] = []; ids_bfull: List[str] = []
    ds_p20: List[Tuple[str, str, str]] = []; ids_p20: List[str] = []
    ds_p30: List[Tuple[str, str, str]] = []; ids_p30: List[str] = []
    for i, (it, cs) in enumerate(zip(unlabeled_items, pool)):
        pt = prompt_cache[i]
        b_l = [float(base_logits[lookup[(i, str(c["text"]))]]) for c in cs]
        v_p = [float(lora_probs[lookup[(i, str(c["text"]))]]) for c in cs]

        best_b = max(range(len(cs)), key=lambda j: (b_l[j], -j))
        worst_b = min(range(len(cs)), key=lambda j: (b_l[j], j))
        bb, wb = str(cs[best_b]["text"]).strip(), str(cs[worst_b]["text"]).strip()
        if bb and wb and canon(bb) != canon(wb) and (b_l[best_b] - b_l[worst_b]) >= 1.5:
            ds_bfull.append((pt, bb, wb)); ids_bfull.append(it.item_id)

        best_v = max(range(len(cs)), key=lambda j: (v_p[j], -j))
        worst_v = min(range(len(cs)), key=lambda j: (v_p[j], j))
        bv, wv = str(cs[best_v]["text"]).strip(), str(cs[worst_v]["text"]).strip()
        if bv and wv and canon(bv) != canon(wv):
            gap = v_p[best_v] - v_p[worst_v]
            if gap >= 0.20:
                ds_p20.append((pt, bv, wv)); ids_p20.append(it.item_id)
            if gap >= 0.30:
                ds_p30.append((pt, bv, wv)); ids_p30.append(it.item_id)

    # Exact matched step-count subsample of base_yesno_dpo_full matching len(ds_p30)
    rng = np.random.default_rng(args.seed)
    n_match = min(len(ds_p30), len(ds_bfull))
    pick_m = sorted(rng.choice(len(ds_bfull), size=n_match, replace=False).tolist())
    ds_bmatch = [ds_bfull[k] for k in pick_m]
    ids_bmatch = [ids_bfull[k] for k in pick_m]

    diag_stats = {
        "base_yesno_dpo_full": _diag_pair_stats(ds_bfull, diag_gold_map, ids_bfull, "dpo"),
        "base_yesno_dpo_matched": _diag_pair_stats(ds_bmatch, diag_gold_map, ids_bmatch, "dpo"),
        "verifier_dpo_p20": _diag_pair_stats(ds_p20, diag_gold_map, ids_p20, "dpo"),
        "verifier_dpo_p30": _diag_pair_stats(ds_p30, diag_gold_map, ids_p30, "dpo"),
    }
    print("=== Zero-Oracle DPO Dataset Purity (post-hoc diag acc) ===", flush=True)
    for k, st in diag_stats.items():
        print(f"  {k:24s}: {st}", flush=True)

    # Train & eval all 4 DPO arms
    print(f"=== Training 4 DPO Arms (epochs={args.epochs}, lr={args.lr}, beta={args.dpo_beta}, eff_bs={args.eff_bs}) ===", flush=True)
    arm_specs = (
        ("arm_base_yesno_dpo_matched", ds_bmatch),
        ("arm_verifier_dpo_p30", ds_p30),
        ("arm_verifier_dpo_p20", ds_p20),
        ("arm_base_yesno_dpo_full", ds_bfull),
    )
    arm_results: Dict[str, Any] = {}
    all_val_y: Dict[str, Dict[int, np.ndarray]] = {}
    val_rows: List[Dict[str, Any]] = [
        {"item_id": r["item_id"], "gold": r["gold"], "frozen_text": r["text"], "frozen_correct": int(r["correct"]), "arms": {}}
        for r in base_val_recs
    ]
    for arm_name, ds_arm in arm_specs:
        meta, vy_ep, vr_ep = _train_dpo_2ep(
            base_model, tokenizer, arm_name, ds_arm,
            val_items, popqa_screen, base_val_y, base_pop_y,
            device, use_chat, lora_r, lora_alpha,
            args.epochs, args.lr, args.eff_bs, args.dpo_beta,
            args.infer_batch_size, args.n_boot, out_dir, args.seed,
        )
        arm_results[arm_name] = meta
        all_val_y[arm_name] = vy_ep
        for i in range(len(val_rows)):
            val_rows[i]["arms"][arm_name] = {
                f"ep{ep}": {"text": vr_ep[ep][i]["text"], "correct": int(vr_ep[ep][i]["correct"])}
                for ep in range(1, args.epochs + 1)
            }

    # Head-to-head paired bootstrap at BOTH ep1 and ep2
    h2h: Dict[str, Any] = {}
    pairs = (
        ("arm_verifier_dpo_p30", "arm_base_yesno_dpo_matched"),
        ("arm_verifier_dpo_p20", "arm_base_yesno_dpo_full"),
        ("arm_verifier_dpo_p30", "arm_base_yesno_dpo_full"),
    )
    for ep in range(1, args.epochs + 1):
        h2h[f"ep{ep}"] = {}
        for c, b in pairs:
            bt = paired_acc_bootstrap(all_val_y[c][ep], all_val_y[b][ep], n_boot=args.n_boot, seed=args.seed)
            h2h[f"ep{ep}"][f"{c}_vs_{b}"] = bt
            print(f"  H2H ep{ep} {c}_vs_{b}: {bt['delta_acc_pp']:+.2f}pp {bt['ci95_pp']} p={bt['p_two_sided']:.4f}", flush=True)

    (out_dir / "rsi_v32b_val_items.jsonl").write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")
    out_obj: Dict[str, Any] = {
        "status": "OK",
        "config": vars(args),
        "val_meta": val_meta,
        "train_meta": tr_meta,
        "frozen_base": {
            "triviaqa_val_acc": round(float(np.mean(base_val_y)), 4),
            "popqa_screen_acc": round(float(np.mean(base_pop_y)), 4),
        },
        "dataset_diag_stats": diag_stats,
        "arms": arm_results,
        "head_to_head_triviaqa": h2h,
        "total_seconds": round(time.monotonic() - t0, 2),
    }
    res_bytes = json.dumps(out_obj, indent=2, sort_keys=True).encode("utf-8")
    res_path = out_dir / "rsi_v32b_results.json"
    res_path.write_bytes(res_bytes)

    manifest_lines = [
        f"{_sha256_file(p)}  {p.name}"
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (out_dir / "SHA256SUMS").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"TRACK3_RSIB_DONE {res_path} sha256={_sha256_bytes(res_bytes)[:16]} seconds={out_obj['total_seconds']}", flush=True)


if __name__ == "__main__":
    main()
