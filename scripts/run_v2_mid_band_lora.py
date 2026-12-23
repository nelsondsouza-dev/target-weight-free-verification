#!/usr/bin/env python3
"""Paper #1 v2 (~8-10 min A100): Native mid-depth-only LoRA verifier training.

Tests the causal Sidequest C hypothesis directly:
  If OLMo-2-7B verification skill concentrates in Q2 (layers 8..15) and Qwen2.5-7B
  in Q3 (layers 14..20), does *natively training* a rank-matched LoRA adapter
  restricted EXCLUSIVELY to that single mid-depth quarter match or beat full-depth
  `post_brier_lora` on zero-shot TriviaQA (n=1,000), sealed cold domains, and
  blind third-family `Meta-Llama-3.1-8B-Instruct`?

Matches Track 3 v3.1 (`run_colab.py`) PopQA split (seed=42, max_items=4000,
2401/799/800), prompt formatting, LoRA (r=16, alpha=32, q/k/v/o), Brier+KL loss,
and checkpoint selection on PopQA dev AUROC.

Local CPU smoke test:
  python run_v2_mid_band_lora.py --self-test

Colab A100 run:
  python run_v2_mid_band_lora.py \
      --ckpt-root __REPO_SCRIPTS__1_5053cf27 \
      --blackbox-jsonl ./runs/track3_blackbox_llama31_8b_5053cf27/target_3rd_family_scored_cands.jsonl \
      --cold-dir ./runs/track3_cold_ood_unsealed_5053cf27 \
      --out-dir ./runs/paper1_v2/mid_band_lora
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn

from sidequest_a_saerens_track3 import (
    TARGET_FILES,
    auroc,
    bayes_utility,
    brier_score,
    ece,
    extract_sc8,
    infer_domain,
    paired_bootstrap_ci,
    u2_vec,
)
from trainer import LoRALinear, post_brier_step, unwrap_lora

LAYER_IDX_RE = re.compile(r"(?:layers|blocks|h)\.(\d+)\b")

DEFAULT_BANDS: Dict[str, Tuple[int, int]] = {
    # Quarter-band indices from Sidequest C causal localization:
    # OLMo-2-7B (32L): Q2 = layers 8..15 (inclusive)
    # Qwen2.5-7B (28L): Q3 = layers 14..20 (inclusive)
    "olmo2_7b": (8, 15),
    "qwen25_7b": (14, 20),
}
MODEL_HF_IDS: Dict[str, str] = {
    "olmo2_7b": "allenai/OLMo-2-1124-7B-Instruct",
    "qwen25_7b": "Qwen/Qwen2.5-7B-Instruct",
}


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def inject_lora_layers(
    model: nn.Module,
    allowed_layers: Set[int],
    target_names: Sequence[str] = ("q_proj", "v_proj", "k_proj", "o_proj"),
    r: int = 16,
    alpha: float = 32.0,
) -> Tuple[List[nn.Parameter], List[str]]:
    """Freeze all base params and inject LoRALinear ONLY inside `allowed_layers`."""
    for p in model.parameters():
        p.requires_grad_(False)

    wrapped_names: List[str] = []
    for mod_name, module in list(model.named_modules()):
        m = LAYER_IDX_RE.search(mod_name)
        if not m:
            continue
        li = int(m.group(1))
        if li not in allowed_layers:
            continue
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in target_names:
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha))
                wrapped_names.append(f"{mod_name}.{child_name}")

    if not wrapped_names:
        raise ValueError(f"No nn.Linear modules matched allowed_layers={sorted(allowed_layers)} target_names={target_names}")
    params = [p for p in model.parameters() if p.requires_grad]
    return params, wrapped_names


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _score_jsonl_candidates(
    model: nn.Module,
    tokenizer: Any,
    rows: Sequence[Dict[str, Any]],
    yes_id: int,
    no_id: int,
    device: str,
    batch_size: int,
    use_chat_template: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Score every unique (prompt, candidate_text) pair in cached Track 3 JSONLs."""
    from run_colab import _format_question_prompt, score_native_probs

    flat_recs: List[Dict[str, Any]] = []
    key_to_idx: Dict[Tuple[int, str], int] = {}
    row_offsets: List[List[int]] = []
    for i, r in enumerate(rows):
        raw_prompt = str(r.get("raw_prompt") or r.get("prompt") or r.get("question") or "")
        prompt_text = _format_question_prompt(tokenizer, raw_prompt, use_chat_template)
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
        model,
        tokenizer,
        flat_recs,
        yes_id,
        no_id,
        include_answer=True,
        device=device,
        batch_size=batch_size,
        return_logits=True,
        use_chat_template=use_chat_template,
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


def _compare_vs_full_lora(
    rows: Sequence[Dict[str, Any]],
    who: str,
    p_mid: np.ndarray,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    n = len(rows)
    greedy_y, sc_y, sc_conf, _, _ = extract_sc8(rows)
    all_y = np.asarray([[int(c["correct"]) for c in r["candidates"]] for r in rows], dtype=np.int64)
    p_full = np.asarray(
        [[float(c["scores"][who]["post_brier_lora"]["prob"]) for c in r["candidates"]] for r in rows],
        dtype=np.float64,
    )
    mid_g, full_g = p_mid[:, 0], p_full[:, 0]
    mid_j = np.argmax(p_mid, axis=1)
    full_j = np.argmax(p_full, axis=1)
    mid_bo8_y = all_y[np.arange(n), mid_j]
    full_bo8_y = all_y[np.arange(n), full_j]
    mid_bo8_p = p_mid[np.arange(n), mid_j]
    full_bo8_p = p_full[np.arange(n), full_j]

    return {
        "n": n,
        "pi_true_greedy": round(float(np.mean(greedy_y)), 4),
        "mid_band": {
            "auroc": round(auroc(greedy_y, mid_g), 4) if auroc(greedy_y, mid_g) is not None else None,
            "brier": round(brier_score(greedy_y, mid_g), 4),
            "ece": round(ece(greedy_y, mid_g, n_bins=10), 4),
            "bo8_acc": round(float(np.mean(mid_bo8_y)), 4),
            "bo8_u2": bayes_utility(mid_bo8_y, mid_bo8_p, penalty=2.0)["total_u"],
        },
        "full_lora_ref": {
            "auroc": round(auroc(greedy_y, full_g), 4) if auroc(greedy_y, full_g) is not None else None,
            "brier": round(brier_score(greedy_y, full_g), 4),
            "ece": round(ece(greedy_y, full_g, n_bins=10), 4),
            "bo8_acc": round(float(np.mean(full_bo8_y)), 4),
            "bo8_u2": bayes_utility(full_bo8_y, full_bo8_p, penalty=2.0)["total_u"],
        },
        "delta_bo8_acc_pp": round(100.0 * float(np.mean(mid_bo8_y) - np.mean(full_bo8_y)), 2),
        "boot_bo8_acc_mid_vs_full": paired_bootstrap_ci(mid_bo8_y, full_bo8_y, n_boot=n_boot, seed=seed, is_sum=False),
        "boot_bo8_u2_mid_vs_full": paired_bootstrap_ci(
            u2_vec(mid_bo8_y, mid_bo8_p), u2_vec(full_bo8_y, full_bo8_p), n_boot=n_boot, seed=seed, is_sum=True
        ),
        "sc8_u2": bayes_utility(sc_y, sc_conf, penalty=2.0)["total_u"],
    }


def run_self_test() -> int:
    """CPU smoke test verifying `inject_lora_layers` touches ONLY the target quarter."""
    class TinyAttn(nn.Module):
        def __init__(self, d: int = 8) -> None:
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)
            self.down_proj = nn.Linear(d, d, bias=False)

    class TinyBlock(nn.Module):
        def __init__(self, d: int = 8) -> None:
            super().__init__()
            self.self_attn = TinyAttn(d)

    class TinyLM(nn.Module):
        def __init__(self, n_layers: int = 32) -> None:
            super().__init__()
            self.layers = nn.ModuleList([TinyBlock() for _ in range(n_layers)])

    m = TinyLM(32)
    allowed = set(range(8, 16))
    params, wrapped = inject_lora_layers(m, allowed_layers=allowed, r=4, alpha=8.0)
    assert len(wrapped) == 8 * 4, f"Expected 32 wrapped linears (8 layers x 4 projs), got {len(wrapped)}"
    for i, blk in enumerate(m.layers):
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            is_lora = isinstance(getattr(blk.self_attn, name), LoRALinear)
            assert is_lora == (i in allowed), f"Layer {i} {name} LoRA state mismatch: {is_lora}"
        assert not isinstance(blk.self_attn.down_proj, LoRALinear), "Unexpected MLP wrapping"
    assert len(params) == 32 * 2
    unwrap_lora(m)
    for blk in m.layers:
        assert not isinstance(blk.self_attn.q_proj, LoRALinear)
    print(f"SELF_TEST_PASS wrapped={len(wrapped)} trainable_tensors={len(params)} allowed={sorted(allowed)}")
    return 0


def train_and_eval_one(who: str, args: argparse.Namespace) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from run_colab import (
        _build_padded_batch,
        _eval_metrics,
        _lm_logits_fn,
        _make_lr_scheduler,
        _set_seed,
        _single_token_id,
        load_items,
        run_forced_pass,
        score_native_probs,
    )

    lo_l, hi_l = DEFAULT_BANDS[who]
    allowed = set(range(lo_l, hi_l + 1))
    hf_id = MODEL_HF_IDS[who]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    use_chat = True

    _set_seed(args.seed)
    t0 = time.monotonic()
    model_out = args.out_dir / who
    model_out.mkdir(parents=True, exist_ok=True)

    train_items, dev_items, screen_items = load_items("popqa", args.max_items, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    yes_id = _single_token_id(tokenizer, "YES")
    no_id = _single_token_id(tokenizer, "NO")

    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tr_recs = run_forced_pass(model, tokenizer, train_items, device, batch_size=args.infer_batch_size, use_chat_template=use_chat)
    dv_recs = run_forced_pass(model, tokenizer, dev_items, device, batch_size=args.infer_batch_size, use_chat_template=use_chat)
    sc_recs = run_forced_pass(model, tokenizer, screen_items, device, batch_size=args.infer_batch_size, use_chat_template=use_chat)
    tr_y = np.asarray([r["correct"] for r in tr_recs], dtype=np.float64)
    dv_y = np.asarray([r["correct"] for r in dv_recs], dtype=np.int64)
    sc_y = np.asarray([r["correct"] for r in sc_recs], dtype=np.int64)

    params, wrapped = inject_lora_layers(model, allowed_layers=allowed, r=args.lora_r, alpha=args.lora_alpha)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    steps_per_ep = (len(tr_recs) + args.batch_size - 1) // args.batch_size
    opt = torch.optim.AdamW(params, lr=args.lr)
    sched = _make_lr_scheduler(opt, max(1, steps_per_ep * args.epochs))

    best_dev_a = -1.0
    best_ep = 1
    best_state: Dict[str, torch.Tensor] | None = None
    by_epoch: List[Dict[str, Any]] = []

    for ep in range(args.epochs):
        perm = np.random.permutation(len(tr_recs))
        ep_losses, ep_kls = [], []
        for start in range(0, len(perm), args.batch_size):
            idx = perm[start : start + args.batch_size]
            chunk = [tr_recs[int(i)] for i in idx]
            inp, attn_mask, p_lens, c_lens, end_pos = _build_padded_batch(
                tokenizer, chunk, True, device, use_chat_template=use_chat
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

        dv_p, _ = score_native_probs(model, tokenizer, dv_recs, yes_id, no_id, True, device, batch_size=args.batch_size, return_logits=True, use_chat_template=use_chat)
        sc_p, _ = score_native_probs(model, tokenizer, sc_recs, yes_id, no_id, True, device, batch_size=args.batch_size, return_logits=True, use_chat_template=use_chat)
        dv_m = _eval_metrics(dv_p, dv_y)
        sc_m = _eval_metrics(sc_p, sc_y)
        mean_kl = round(float(np.mean(ep_kls)), 5) if ep_kls else None
        by_epoch.append({"epoch": ep + 1, "loss": round(float(np.mean(ep_losses)), 5), "kl": mean_kl, "dev": dv_m, "screen": sc_m})
        print(f"  [{who} L{lo_l}-{hi_l}] ep {ep+1}/{args.epochs} loss={np.mean(ep_losses):.4f} kl={mean_kl} dev_a={dv_m['auroc']} scr_a={sc_m['auroc']} scr_ece={sc_m['ece']:.4f}", flush=True)
        cur_a = dv_m["auroc"] if dv_m["auroc"] is not None else -1.0
        if cur_a > best_dev_a or best_state is None:
            best_dev_a = cur_a
            best_ep = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}

    assert best_state is not None
    sd = model.state_dict()
    for k, v in best_state.items():
        sd[k].copy_(v.to(device))
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    torch.save(best_state, model_out / "mid_band_post_brier_lora.pt")

    # Evaluate on cached OOD + blind 3rd-family JSONLs against embedded full-depth post_brier_lora scores
    eval_targets: Dict[str, Path] = {}
    if args.blackbox_jsonl and args.blackbox_jsonl.exists():
        eval_targets["blackbox_llama31_8b"] = args.blackbox_jsonl
    if args.cold_dir:
        for tkey in ("cold_olmo2_7b", "cold_qwen25_7b"):
            p = args.cold_dir / TARGET_FILES[tkey]
            if p.exists():
                eval_targets[tkey] = p

    ood_eval: Dict[str, Any] = {}
    for tkey, tpath in eval_targets.items():
        rows = _read_jsonl(tpath)
        if who not in rows[0]["candidates"][0].get("scores", {}):
            continue
        p_mat, _ = _score_jsonl_candidates(
            model, tokenizer, rows, yes_id, no_id, device, batch_size=args.batch_size, use_chat_template=use_chat
        )
        by_dom: Dict[str, List[int]] = {"all_combined": list(range(len(rows)))}
        for i, r in enumerate(rows):
            by_dom.setdefault(infer_domain(r.get("item_id", "")), []).append(i)
        ood_eval[tkey] = {}
        for dname, idxs in sorted(by_dom.items()):
            sub_rows = [rows[i] for i in idxs]
            sub_p = p_mat[idxs]
            ood_eval[tkey][dname] = _compare_vs_full_lora(sub_rows, who, sub_p, n_boot=args.n_boot, seed=args.seed)

    unwrap_lora(model)
    del model, opt, sched, params, best_state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": hf_id,
        "band_layers_inclusive": [lo_l, hi_l],
        "n_wrapped_linears": len(wrapped),
        "best_ep": best_ep,
        "by_epoch": by_epoch,
        "ood_vs_full_lora": ood_eval,
        "seconds": round(time.monotonic() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--models", nargs="+", default=["olmo2_7b", "qwen25_7b"])
    ap.add_argument("--ckpt-root", type=Path)
    ap.add_argument("--blackbox-jsonl", type=Path)
    ap.add_argument("--cold-dir", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--max-items", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--infer-batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl-beta", type=float, default=0.05)
    ap.add_argument("--brier-weight", type=float, default=0.5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    assert args.out_dir, "--out-dir required unless --self-test"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {
        "experiment": "paper1_v2_native_mid_band_post_brier_lora",
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "models": {},
    }
    for who in args.models:
        summary["models"][who] = train_and_eval_one(who, args)

    out_path = args.out_dir / "v2_mid_band_lora_results.json"
    payload = json.dumps(summary, indent=2).encode("utf-8")
    out_path.write_bytes(payload)
    print(f"V2_MID_BAND_DONE {out_path} sha256={_sha256_bytes(payload)[:16]} bytes={len(payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
