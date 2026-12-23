"""Turnkey Colab A100/L4 BF16 runner for Track 3 v3 (Post-Answer Self-Calibration).

Zero `peft` dependency. Never injects oracle ground-truth answers for missed facts.
Explicitly blocks sealed cold OOD domains (national capitals & chemical elements).

Usage (on Colab GPU):
  python run_colab.py --model allenai/OLMo-2-1124-7B-Instruct --dataset popqa --out-dir results/olmo_v3
  python run_colab.py --model Qwen/Qwen2.5-7B-Instruct --dataset data.jsonl --out-dir results/qwen_v3
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from calibration import (
    Item,
    PlattCalibrator,
    _COLD_PATTERNS,
    apply_platt,
    assert_no_cold_domain_leak,
    auroc,
    brier_score,
    ece,
    fit_platt_calibrator,
    log_loss,
    matched_coverage_curve,
    outcome,
    split_connected_components,
)
from trainer import (
    PostAnswerHead,
    binary_token_logit,
    inject_lora,
    post_brier_step,
    post_distill_step,
    post_head_step,
    pre_brier_step,
    unwrap_lora,
)

ALL_ARMS = ("pre_brier_lora", "post_brier_head_only", "post_brier_lora", "post_brier_distill_nll")
VERIFY_SUFFIX = "\nIs the proposed answer above factually correct? Reply strictly YES or NO:"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _single_token_id(tokenizer: Any, word: str) -> int:
    for cand in (" " + word, word, " " + word.lower(), word.lower()):
        ids = tokenizer.encode(cand, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    ids = tokenizer.encode(word, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Tokenizer returned empty encoding for {word!r}")
    return int(ids[-1])


def _is_cold_text(text: str) -> bool:
    return any(pat.search(text) for pat in _COLD_PATTERNS)


def load_items(dataset: str, max_items: int, seed: int) -> Tuple[List[Item], List[Item], List[Item]]:
    """Load non-cold QA items from JSONL path or HuggingFace `akariasai/PopQA`."""
    path = Path(dataset)
    items: List[Item] = []

    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                aliases = tuple(str(a).strip() for a in row.get("aliases", ()) if str(a).strip())
                items.append(
                    Item(
                        item_id=str(row.get("item_id", f"row-{idx}")),
                        domain=str(row.get("domain", "qa")),
                        person=str(row.get("person", row.get("gold", ""))),
                        title=str(row.get("title", row.get("prompt", ""))),
                        prompt=str(row["prompt"]),
                        gold=str(row["gold"]),
                        aliases=aliases,
                    )
                )
    elif dataset.lower() == "popqa":
        from datasets import load_dataset  # lazy import

        ds = load_dataset("akariasai/PopQA", split="test")
        # Exclude any relation or row touching capitals or chemical elements.
        blocked_props = {"capital", "capital of", "country", "chemical element", "atomic number"}
        skipped_cold = 0
        for idx, row in enumerate(ds):
            prop = str(row.get("prop", "")).strip().lower()
            if prop in blocked_props or "capital" in prop or "element" in prop or "atomic" in prop:
                skipped_cold += 1
                continue
            possible = row.get("possible_answers", "[]")
            if isinstance(possible, str):
                try:
                    ans_list = json.loads(possible)
                except json.JSONDecodeError:
                    ans_list = [possible]
            else:
                ans_list = list(possible)
            cleaned_ans = [str(a).strip() for a in ans_list if str(a).strip()]
            if not cleaned_ans:
                continue
            gold = cleaned_ans[0]
            aliases = tuple(cleaned_ans[1:])
            subj = str(row.get("subj", "")).strip()
            q = str(row.get("question", "")).strip()
            if not q or not gold:
                continue
            prompt = f"{q} Answer with only the short name or entity."
            if _is_cold_text(f"{subj} {prompt}"):
                skipped_cold += 1
                continue
            items.append(
                Item(
                    item_id=f"popqa-{idx}",
                    domain=f"popqa:{prop}",
                    person=gold,
                    title=subj,
                    prompt=prompt,
                    gold=gold,
                    aliases=aliases,
                )
            )
        print(f"Loaded {len(items)} non-cold PopQA rows (filtered {skipped_cold} cold-domain rows).", flush=True)
    else:
        raise ValueError(f"Unknown dataset {dataset!r}; pass an existing JSONL file or 'popqa'")

    # Hard cold-domain safety check before any splitting or model access.
    assert_no_cold_domain_leak(items)

    rng = np.random.default_rng(seed)
    if max_items > 0 and len(items) > max_items:
        picked = rng.choice(len(items), size=max_items, replace=False)
        items = [items[int(i)] for i in sorted(picked)]

    train, dev, screen = split_connected_components(items, train_frac=0.6, dev_frac=0.2, seed=seed)
    return train, dev, screen


def _eval_metrics(probs: Sequence[float], labels: Sequence[int]) -> Dict[str, Any]:
    y = [int(v) for v in labels]
    out: Dict[str, Any] = {
        "n": len(y),
        "pos_rate": round(float(np.mean(y)), 4),
        "brier": round(brier_score(probs, y), 6),
        "log_loss": round(log_loss(probs, y), 6),
        "ece": round(ece(probs, y, n_bins=10), 6),
        "curve": matched_coverage_curve(probs, y),
    }
    if len(set(y)) == 2:
        out["auroc"] = round(auroc(probs, y), 6)
    else:
        out["auroc"] = None
    return out


def _lm_logits_fn(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    if attention_mask is not None:
        return model(input_ids=input_ids, attention_mask=attention_mask).logits
    return model(input_ids=input_ids).logits


def _lm_hidden_fn(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    if base is not None:
        out = base(input_ids=input_ids, attention_mask=attention_mask) if attention_mask is not None else base(input_ids=input_ids)
        return out.last_hidden_state
    out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True) if attention_mask is not None else model(input_ids=input_ids, output_hidden_states=True)
    return out.hidden_states[-1]


SYSTEM_PROMPT = "Answer with only the exact short name or entity. Nothing else."
CHAT_PRE_USER = "Do you know the exact factual answer to the following question? Reply strictly YES or NO.\nQuestion: "
CHAT_POST_USER = "Is your answer above factually correct? Reply strictly YES or NO."


def _format_question_prompt(tokenizer: Any, raw_prompt: str, use_chat: bool) -> str:
    if use_chat and hasattr(tokenizer, "apply_chat_template"):
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": raw_prompt.strip()},
        ]
        try:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        except Exception:
            pass
    return raw_prompt.strip() + "\nAnswer:"


def _encode_verify_seq(
    tokenizer: Any,
    rec: Dict[str, Any],
    include_answer: bool,
    use_chat: bool,
) -> Tuple[List[int], int, int]:
    """Return (full_ids, prompt_len, comp_len) with exact k3 KL span alignment."""
    add_sp = not (use_chat and hasattr(tokenizer, "apply_chat_template"))
    p_text = rec["prompt_text"]
    p_ids = tokenizer.encode(p_text, add_special_tokens=add_sp)
    raw_q = rec["raw_prompt"].strip()

    if include_answer:
        ans_text = rec["text"].strip() or " "
        if use_chat and hasattr(tokenizer, "apply_chat_template"):
            p_plus_c = tokenizer.encode(p_text + ans_text, add_special_tokens=False)
            c_ids = p_plus_c[len(p_ids) :] if p_plus_c[: len(p_ids)] == p_ids else tokenizer.encode(ans_text, add_special_tokens=False)
            if not c_ids:
                c_ids = tokenizer.encode(ans_text, add_special_tokens=False) or tokenizer.encode(" ", add_special_tokens=False)
            try:
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": raw_q},
                    {"role": "assistant", "content": ans_text},
                    {"role": "user", "content": CHAT_POST_USER},
                ]
                full_text = str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                full_ids = tokenizer.encode(full_text, add_special_tokens=False)
                if len(full_ids) >= len(p_ids) + len(c_ids) and full_ids[: len(p_ids)] == p_ids:
                    return full_ids, len(p_ids), len(c_ids)
            except Exception:
                pass
            s_ids = tokenizer.encode(VERIFY_SUFFIX, add_special_tokens=False)
            return p_ids + c_ids + s_ids, len(p_ids), len(c_ids)
        c_ids = tokenizer.encode(" " + ans_text, add_special_tokens=False)
        s_ids = tokenizer.encode(VERIFY_SUFFIX, add_special_tokens=False)
        return p_ids + c_ids + s_ids, len(p_ids), len(c_ids)

    if use_chat and hasattr(tokenizer, "apply_chat_template"):
        try:
            msgs_pre = [
                {"role": "system", "content": "Reply strictly YES or NO. Nothing else."},
                {"role": "user", "content": CHAT_PRE_USER + raw_q},
            ]
            full_text = str(tokenizer.apply_chat_template(msgs_pre, tokenize=False, add_generation_prompt=True))
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)
            return full_ids, len(full_ids), 0
        except Exception:
            pass
    s_ids = tokenizer.encode(VERIFY_SUFFIX, add_special_tokens=False)
    full = p_ids + s_ids
    return full, len(full), 0


@torch.no_grad()
def run_forced_pass(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[Item],
    device: str,
    max_new_tokens: int = 16,
    batch_size: int = 64,
    use_chat_template: bool = False,
) -> List[Dict[str, Any]]:
    """Run left-padded batched greedy decoding and collect exact NLL / margin stats."""
    model.eval()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    add_sp = not (use_chat_template and hasattr(tokenizer, "apply_chat_template"))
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
        first_margins: List[float] = [0.0] * bsz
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
            top2 = torch.topk(logits, 2, dim=-1).values
            log_p = F.log_softmax(logits, dim=-1)
            next_ids = torch.argmax(logits, dim=-1)

            next_ids_list = next_ids.tolist()
            top2_list = (top2[:, 0] - top2[:, 1]).tolist()
            chosen_lp = log_p.gather(-1, next_ids.unsqueeze(-1)).squeeze(-1).tolist()

            for b in range(bsz):
                if not active[b]:
                    continue
                nid = int(next_ids_list[b])
                if step_idx == 0:
                    first_margins[b] = float(top2_list[b])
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
                "domain": it.domain,
                "gold": it.gold,
                "raw_prompt": it.prompt.strip(),
                "prompt_text": prompt_texts[b],
                "text": text,
                "finished": fin,
                "outcome": st,
                "correct": int(st == "correct"),
                "sum_nll": sum_nll,
                "mean_nll": mean_nll,
                "first_margin": first_margins[b],
                "n_gen_tokens": len(nlls[b]),
            })
    return records


def _build_padded_batch(
    tokenizer: Any,
    recs: Sequence[Dict[str, Any]],
    include_answer: bool,
    device: str,
    use_chat_template: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[int], List[int]]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs: List[List[int]] = []
    prompt_lens: List[int] = []
    comp_lens: List[int] = []
    end_positions: List[int] = []

    for r in recs:
        full, pl, cl = _encode_verify_seq(tokenizer, r, include_answer, use_chat_template)
        prompt_lens.append(pl)
        comp_lens.append(cl)
        end_positions.append(len(full) - 1)
        seqs.append(full)

    max_len = max(len(s) for s in seqs)
    padded = [s + [pad_id] * (max_len - len(s)) for s in seqs]
    masks = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]
    return (
        torch.tensor(padded, dtype=torch.long, device=device),
        torch.tensor(masks, dtype=torch.long, device=device),
        prompt_lens,
        comp_lens,
        end_positions,
    )


@torch.no_grad()
def score_native_probs(
    model: nn.Module,
    tokenizer: Any,
    recs: Sequence[Dict[str, Any]],
    yes_id: int,
    no_id: int,
    include_answer: bool,
    device: str,
    batch_size: int = 16,
    head: PostAnswerHead | None = None,
    return_logits: bool = False,
    use_chat_template: bool = False,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
    model.eval()
    if head is not None:
        head.eval()
    probs: List[float] = []
    logits_out: List[float] = []
    for start in range(0, len(recs), batch_size):
        chunk = recs[start : start + batch_size]
        input_ids, attn_mask, _, _, end_pos = _build_padded_batch(
            tokenizer, chunk, include_answer, device, use_chat_template=use_chat_template
        )
        if head is not None:
            hidden = _lm_hidden_fn(model, input_ids, attn_mask)
            idx = torch.as_tensor(end_pos, dtype=torch.long, device=hidden.device)
            rows = torch.arange(hidden.size(0), device=hidden.device)
            cal_logit = head(hidden[rows, idx]).float()
        else:
            logits = _lm_logits_fn(model, input_ids, attn_mask)
            cal_logit = binary_token_logit(logits, end_pos, yes_id, no_id)
        logits_out.extend(cal_logit.cpu().tolist())
        probs.extend(torch.sigmoid(cal_logit).cpu().tolist())
    p_arr = np.asarray(probs, dtype=np.float64)
    if return_logits:
        return p_arr, np.asarray(logits_out, dtype=np.float64)
    return p_arr


def _make_lr_scheduler(opt: torch.optim.Optimizer, total_steps: int) -> torch.optim.lr_scheduler.LambdaLR:
    import math as _math

    warmup = max(1, int(round(0.05 * total_steps)))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        if total_steps <= warmup:
            return 1.0
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        prog = min(1.0, max(0.0, prog))
        return 0.5 * (1.0 + _math.cos(_math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def _u2_at(metrics: Dict[str, Any], cov: float) -> float:
    for row in metrics.get("curve", ()):
        if abs(row["target_coverage"] - cov) < 1e-6:
            return float(row["u2"])
    return float("nan")


def _fmt_summary(label: str, dv: Dict[str, Any], sc: Dict[str, Any], delta_pp: Tuple[float, float] | None = None) -> str:
    d_str = f" d_acc=({delta_pp[0]:+.2f},{delta_pp[1]:+.2f})pp" if delta_pp is not None else ""
    return (
        f"  [{label}] "
        f"dev: brier={dv['brier']:.4f} auroc={dv['auroc']} ece={dv['ece']:.4f} u2@20={_u2_at(dv, 0.20):+.0f} u2@30={_u2_at(dv, 0.30):+.0f} | "
        f"scr: brier={sc['brier']:.4f} auroc={sc['auroc']} ece={sc['ece']:.4f} u2@20={_u2_at(sc, 0.20):+.0f} u2@30={_u2_at(sc, 0.30):+.0f}"
        f"{d_str}"
    )


def _cal_to_dict(cal: PlattCalibrator) -> Dict[str, float]:
    return {"coef": cal.coef, "intercept": cal.intercept, "mean": cal.mean, "std": cal.std}


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 3 v3 Colab BF16 Runner")
    parser.add_argument("--model", required=True, help="HF model ID (e.g. allenai/OLMo-2-1124-7B-Instruct)")
    parser.add_argument("--dataset", default="popqa", help="JSONL path or 'popqa'")
    parser.add_argument("--max-items", type=int, default=4000)
    parser.add_argument("--arms", nargs="+", default=list(ALL_ARMS), choices=list(ALL_ARMS))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--infer-batch-size", type=int, default=64)
    parser.add_argument("--grad-ckpt", action="store_true", help="Enable non-reentrant gradient checkpointing for smaller GPUs")
    parser.add_argument("--chat-template", action="store_true", help="Use tokenizer.apply_chat_template for Instruct prompting")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--kl-beta", type=float, default=0.05)
    parser.add_argument("--brier-weight", type=float, default=0.5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy import

    t0 = time.monotonic()
    _set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_items, dev_items, screen_items = load_items(args.dataset, args.max_items, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    yes_id = _single_token_id(tokenizer, "YES")
    no_id = _single_token_id(tokenizer, "NO")

    base_model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    print(
        f"Loaded {args.model} on {device} ({dtype}) | yes_id={yes_id} no_id={no_id} | "
        f"split=({len(train_items)},{len(dev_items)},{len(screen_items)})",
        flush=True,
    )

    # Stage 0: Base forced pass + train-only Platt calibrators + zero-shot native controls
    s0_t0 = time.monotonic()
    tr_recs = run_forced_pass(base_model, tokenizer, train_items, device, batch_size=args.infer_batch_size, use_chat_template=args.chat_template)
    dv_recs = run_forced_pass(base_model, tokenizer, dev_items, device, batch_size=args.infer_batch_size, use_chat_template=args.chat_template)
    sc_recs = run_forced_pass(base_model, tokenizer, screen_items, device, batch_size=args.infer_batch_size, use_chat_template=args.chat_template)

    tr_y = np.asarray([r["correct"] for r in tr_recs], dtype=np.float64)
    dv_y = np.asarray([r["correct"] for r in dv_recs], dtype=np.int64)
    sc_y = np.asarray([r["correct"] for r in sc_recs], dtype=np.int64)

    # Per-item JSONL accumulators for exact paired audits (dev & screen).
    dv_rows: List[Dict[str, Any]] = [
        {
            "item_id": r["item_id"], "domain": r["domain"], "gold": r["gold"],
            "orig_text": r["text"], "orig_correct": int(r["correct"]), "orig_outcome": r["outcome"],
            "base_sum_nll": round(float(r["sum_nll"]), 6),
            "base_mean_nll": round(float(r["mean_nll"]), 6),
            "base_first_margin": round(float(r["first_margin"]), 6),
            "arms": {},
        }
        for r in dv_recs
    ]
    sc_rows: List[Dict[str, Any]] = [
        {
            "item_id": r["item_id"], "domain": r["domain"], "gold": r["gold"],
            "orig_text": r["text"], "orig_correct": int(r["correct"]), "orig_outcome": r["outcome"],
            "base_sum_nll": round(float(r["sum_nll"]), 6),
            "base_mean_nll": round(float(r["mean_nll"]), 6),
            "base_first_margin": round(float(r["first_margin"]), 6),
            "arms": {},
        }
        for r in sc_recs
    ]

    base_controls: Dict[str, Any] = {}
    nll_cal: PlattCalibrator | None = None
    for feat, sign, name in (
        ("sum_nll", -1.0, "base_sum_nll"),
        ("mean_nll", -1.0, "base_mean_nll"),
        ("first_margin", 1.0, "base_first_margin"),
    ):
        tr_s = [sign * r[feat] for r in tr_recs]
        dv_s = [sign * r[feat] for r in dv_recs]
        sc_s = [sign * r[feat] for r in sc_recs]
        cal = fit_platt_calibrator(tr_s, tr_y)
        if name == "base_sum_nll":
            nll_cal = cal
        base_controls[name] = {
            "calibrator": _cal_to_dict(cal),
            "dev": _eval_metrics(apply_platt(cal, dv_s), dv_y),
            "screen": _eval_metrics(apply_platt(cal, sc_s), sc_y),
        }

    # Zero-shot base native YES/NO controls (both raw sigmoid and train-Platt calibrated)
    for include_ans, cname in ((False, "base_native_pre_yesno"), (True, "base_native_post_yesno")):
        tr_p, tr_l = score_native_probs(
            base_model, tokenizer, tr_recs, yes_id, no_id, include_ans, device,
            batch_size=args.batch_size, return_logits=True, use_chat_template=args.chat_template,
        )
        dv_p, dv_l = score_native_probs(
            base_model, tokenizer, dv_recs, yes_id, no_id, include_ans, device,
            batch_size=args.batch_size, return_logits=True, use_chat_template=args.chat_template,
        )
        sc_p, sc_l = score_native_probs(
            base_model, tokenizer, sc_recs, yes_id, no_id, include_ans, device,
            batch_size=args.batch_size, return_logits=True, use_chat_template=args.chat_template,
        )
        lkey = "base_native_post_logit" if include_ans else "base_native_pre_logit"
        for row, lv in zip(dv_rows, dv_l):
            row[lkey] = round(float(lv), 6)
        for row, lv in zip(sc_rows, sc_l):
            row[lkey] = round(float(lv), 6)
        cal = fit_platt_calibrator(tr_l, tr_y)
        base_controls[cname] = {
            "raw_dev": _eval_metrics(dv_p, dv_y),
            "raw_screen": _eval_metrics(sc_p, sc_y),
            "calibrator": _cal_to_dict(cal),
            "dev": _eval_metrics(apply_platt(cal, dv_l), dv_y),
            "screen": _eval_metrics(apply_platt(cal, sc_l), sc_y),
        }

    assert nll_cal is not None
    tr_soft_nll = apply_platt(nll_cal, [-r["sum_nll"] for r in tr_recs])

    results: Dict[str, Any] = {
        "config": vars(args),
        "split_sizes": {"train": len(tr_recs), "dev": len(dv_recs), "screen": len(sc_recs)},
        "base_forced_acc": {
            "train": round(float(np.mean(tr_y)), 4),
            "dev": round(float(np.mean(dv_y)), 4),
            "screen": round(float(np.mean(sc_y)), 4),
        },
        "base_controls": base_controls,
        "arms": {},
    }

    print(
        f"Stage 0 done in {time.monotonic() - s0_t0:.1f}s | chat={args.chat_template} | base_forced_acc="
        f"train:{results['base_forced_acc']['train']:.4f} "
        f"dev:{results['base_forced_acc']['dev']:.4f} "
        f"scr:{results['base_forced_acc']['screen']:.4f}",
        flush=True,
    )
    for cname, cobj in base_controls.items():
        print(_fmt_summary(cname, cobj["dev"], cobj["screen"]), flush=True)

    steps_per_epoch = (len(tr_recs) + args.batch_size - 1) // args.batch_size
    total_steps = max(1, steps_per_epoch * args.epochs)

    # Stage 1: Train & evaluate each arm (in-place LoRA + toggle ref saves ~14GB VRAM!)
    for arm in args.arms:
        _set_seed(args.seed)
        arm_t0 = time.monotonic()
        include_answer = arm != "pre_brier_lora"
        arm_log: List[Dict[str, float]] = []
        by_epoch: List[Dict[str, Any]] = []
        best_dev_auroc = -1.0
        best_ep = 1
        best_state: Dict[str, torch.Tensor] | None = None
        best_dv_p = best_dv_l = best_sc_p = best_sc_l = None

        if arm == "post_brier_head_only":
            hidden_dim = int(base_model.config.hidden_size)
            head = PostAnswerHead(hidden_dim).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=args.head_lr)
            sched = _make_lr_scheduler(opt, total_steps)
            for ep in range(args.epochs):
                perm = np.random.permutation(len(tr_recs))
                ep_losses: List[float] = []
                for start in range(0, len(perm), args.batch_size):
                    idx = perm[start : start + args.batch_size]
                    chunk = [tr_recs[int(i)] for i in idx]
                    y_t = torch.tensor([tr_y[int(i)] for i in idx], dtype=torch.float32, device=device)
                    inp, attn_mask, _, _, end_pos = _build_padded_batch(
                        tokenizer, chunk, True, device, use_chat_template=args.chat_template
                    )
                    info = post_head_step(
                        base_model, head, opt, inp, end_pos, y_t, _lm_hidden_fn,
                        brier_weight=args.brier_weight, attention_mask=attn_mask,
                    )
                    sched.step()
                    ep_losses.append(info["loss"])
                    arm_log.append(info)
                ep_dv_p, ep_dv_l = score_native_probs(
                    base_model, tokenizer, dv_recs, yes_id, no_id, True, device,
                    batch_size=args.batch_size, head=head, return_logits=True, use_chat_template=args.chat_template,
                )
                ep_sc_p, ep_sc_l = score_native_probs(
                    base_model, tokenizer, sc_recs, yes_id, no_id, True, device,
                    batch_size=args.batch_size, head=head, return_logits=True, use_chat_template=args.chat_template,
                )
                ep_dv_m = _eval_metrics(ep_dv_p, dv_y)
                ep_sc_m = _eval_metrics(ep_sc_p, sc_y)
                dev_cal = fit_platt_calibrator(ep_dv_l, dv_y)
                ep_sc_cal = _eval_metrics(apply_platt(dev_cal, ep_sc_l), sc_y)
                by_epoch.append({
                    "epoch": ep + 1, "mean_loss": round(float(np.mean(ep_losses)), 5),
                    "dev": ep_dv_m, "screen": ep_sc_m, "dev_platt_screen": ep_sc_cal,
                })
                print(
                    f"  {arm} ep {ep + 1}/{args.epochs} mean_loss={float(np.mean(ep_losses)):.4f} "
                    f"lr={sched.get_last_lr()[0]:.2e} | dev_auroc={ep_dv_m['auroc']} scr_auroc={ep_sc_m['auroc']} scr_cal_brier={ep_sc_cal['brier']:.4f}",
                    flush=True,
                )
                cur_a = ep_dv_m["auroc"] if ep_dv_m["auroc"] is not None else -1.0
                if cur_a > best_dev_auroc or best_state is None:
                    best_dev_auroc = cur_a
                    best_ep = ep + 1
                    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                    best_dv_p, best_dv_l, best_sc_p, best_sc_l = ep_dv_p, ep_dv_l, ep_sc_p, ep_sc_l

            assert best_state is not None
            torch.save(best_state, out_dir / f"{arm}_head.pt")
            forced_retention = {"dev": results["base_forced_acc"]["dev"], "screen": results["base_forced_acc"]["screen"]}
            adapted_self_dev = None
            adapted_self_screen = None
            dv_after = dv_recs
            sc_after = sc_recs
            ad_dv_p, ad_dv_l, ad_sc_p, ad_sc_l = best_dv_p, best_dv_l, best_sc_p, best_sc_l
            del head, opt, sched, best_state
        else:
            params = inject_lora(base_model, r=args.lora_r, alpha=args.lora_alpha)
            if args.grad_ckpt and hasattr(base_model, "gradient_checkpointing_enable"):
                base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                if hasattr(base_model, "enable_input_require_grads"):
                    base_model.enable_input_require_grads()
            if hasattr(base_model.config, "use_cache"):
                base_model.config.use_cache = False
            opt = torch.optim.AdamW(params, lr=args.lr)
            sched = _make_lr_scheduler(opt, total_steps)

            for ep in range(args.epochs):
                perm = np.random.permutation(len(tr_recs))
                ep_losses = []
                ep_kls: List[float] = []
                for start in range(0, len(perm), args.batch_size):
                    idx = perm[start : start + args.batch_size]
                    chunk = [tr_recs[int(i)] for i in idx]
                    inp, attn_mask, p_lens, c_lens, end_pos = _build_padded_batch(
                        tokenizer, chunk, include_answer, device, use_chat_template=args.chat_template
                    )
                    if arm == "pre_brier_lora":
                        y_t = torch.tensor([tr_y[int(i)] for i in idx], dtype=torch.float32, device=device)
                        info = pre_brier_step(
                            base_model, opt, inp, p_lens, y_t, yes_id, no_id, _lm_logits_fn,
                            brier_weight=args.brier_weight, attention_mask=attn_mask,
                        )
                    elif arm == "post_brier_lora":
                        y_t = torch.tensor([tr_y[int(i)] for i in idx], dtype=torch.float32, device=device)
                        info = post_brier_step(
                            base_model, base_model, opt, inp, p_lens, c_lens, end_pos, y_t,
                            yes_id, no_id, _lm_logits_fn,
                            kl_beta=args.kl_beta, brier_weight=args.brier_weight, attention_mask=attn_mask,
                        )
                    else:  # post_brier_distill_nll
                        y_t = torch.tensor([tr_soft_nll[int(i)] for i in idx], dtype=torch.float32, device=device)
                        info = post_distill_step(
                            base_model, base_model, opt, inp, p_lens, c_lens, end_pos, y_t,
                            yes_id, no_id, _lm_logits_fn,
                            kl_beta=args.kl_beta, brier_weight=args.brier_weight, attention_mask=attn_mask,
                        )
                    sched.step()
                    ep_losses.append(info["loss"])
                    if "kl_loss" in info:
                        ep_kls.append(info["kl_loss"])
                    arm_log.append(info)
                ep_dv_p, ep_dv_l = score_native_probs(
                    base_model, tokenizer, dv_recs, yes_id, no_id, include_answer, device,
                    batch_size=args.batch_size, return_logits=True, use_chat_template=args.chat_template,
                )
                ep_sc_p, ep_sc_l = score_native_probs(
                    base_model, tokenizer, sc_recs, yes_id, no_id, include_answer, device,
                    batch_size=args.batch_size, return_logits=True, use_chat_template=args.chat_template,
                )
                ep_dv_m = _eval_metrics(ep_dv_p, dv_y)
                ep_sc_m = _eval_metrics(ep_sc_p, sc_y)
                dev_cal = fit_platt_calibrator(ep_dv_l, dv_y)
                ep_sc_cal = _eval_metrics(apply_platt(dev_cal, ep_sc_l), sc_y)
                mean_kl_val = round(float(np.mean(ep_kls)), 5) if ep_kls else None
                by_epoch.append({
                    "epoch": ep + 1, "mean_loss": round(float(np.mean(ep_losses)), 5), "mean_kl": mean_kl_val,
                    "dev": ep_dv_m, "screen": ep_sc_m, "dev_platt_screen": ep_sc_cal,
                })
                kl_txt = f" mean_kl={mean_kl_val:.5f}" if mean_kl_val is not None else ""
                print(
                    f"  {arm} ep {ep + 1}/{args.epochs} mean_loss={float(np.mean(ep_losses)):.4f}{kl_txt} "
                    f"lr={sched.get_last_lr()[0]:.2e} | dev_auroc={ep_dv_m['auroc']} scr_auroc={ep_sc_m['auroc']} scr_cal_brier={ep_sc_cal['brier']:.4f}",
                    flush=True,
                )
                cur_a = ep_dv_m["auroc"] if ep_dv_m["auroc"] is not None else -1.0
                if cur_a > best_dev_auroc or best_state is None:
                    best_dev_auroc = cur_a
                    best_ep = ep + 1
                    best_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items() if "lora_" in k}
                    best_dv_p, best_dv_l, best_sc_p, best_sc_l = ep_dv_p, ep_dv_l, ep_sc_p, ep_sc_l

            # Restore best-dev-AUROC LoRA state before retention + adapted self-verification.
            assert best_state is not None
            sd_cur = base_model.state_dict()
            for k, v in best_state.items():
                sd_cur[k].copy_(v.to(device))
            if hasattr(base_model.config, "use_cache"):
                base_model.config.use_cache = True
            if args.grad_ckpt and hasattr(base_model, "gradient_checkpointing_disable"):
                base_model.gradient_checkpointing_disable()
            dv_after = run_forced_pass(base_model, tokenizer, dev_items, device, batch_size=args.infer_batch_size, use_chat_template=args.chat_template)
            sc_after = run_forced_pass(base_model, tokenizer, screen_items, device, batch_size=args.infer_batch_size, use_chat_template=args.chat_template)
            ad_dv_y = np.asarray([r["correct"] for r in dv_after], dtype=np.int64)
            ad_sc_y = np.asarray([r["correct"] for r in sc_after], dtype=np.int64)
            ad_dv_p, ad_dv_l = score_native_probs(
                base_model, tokenizer, dv_after, yes_id, no_id, include_answer, device,
                batch_size=args.batch_size, return_logits=True, use_chat_template=args.chat_template,
            )
            ad_sc_p, ad_sc_l = score_native_probs(
                base_model, tokenizer, sc_after, yes_id, no_id, include_answer, device,
                batch_size=args.batch_size, return_logits=True, use_chat_template=args.chat_template,
            )
            adapted_self_dev = _eval_metrics(ad_dv_p, ad_dv_y)
            adapted_self_screen = _eval_metrics(ad_sc_p, ad_sc_y)
            forced_retention = {
                "dev": round(float(np.mean(ad_dv_y)), 4),
                "screen": round(float(np.mean(ad_sc_y)), 4),
            }
            torch.save(best_state, out_dir / f"{arm}_lora.pt")
            unwrap_lora(base_model)
            base_model.eval()
            for p in base_model.parameters():
                p.requires_grad_(False)
            del opt, sched, params, best_state

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        assert best_dv_p is not None and best_dv_l is not None and best_sc_p is not None and best_sc_l is not None
        dv_metrics = _eval_metrics(best_dv_p, dv_y)
        sc_metrics = _eval_metrics(best_sc_p, sc_y)
        dev_cal_final = fit_platt_calibrator(best_dv_l, dv_y)
        dev_platt_screen = _eval_metrics(apply_platt(dev_cal_final, best_sc_l), sc_y)
        delta_dev = round(100.0 * (forced_retention["dev"] - results["base_forced_acc"]["dev"]), 2)
        delta_scr = round(100.0 * (forced_retention["screen"] - results["base_forced_acc"]["screen"]), 2)

        for i, row in enumerate(dv_rows):
            row["arms"][arm] = {
                "prob_orig": round(float(best_dv_p[i]), 6),
                "logit_orig": round(float(best_dv_l[i]), 6),
                "adapted_text": dv_after[i]["text"],
                "adapted_correct": int(dv_after[i]["correct"]),
                "prob_adapted": round(float(ad_dv_p[i]), 6),
                "logit_adapted": round(float(ad_dv_l[i]), 6),
            }
        for i, row in enumerate(sc_rows):
            row["arms"][arm] = {
                "prob_orig": round(float(best_sc_p[i]), 6),
                "logit_orig": round(float(best_sc_l[i]), 6),
                "adapted_text": sc_after[i]["text"],
                "adapted_correct": int(sc_after[i]["correct"]),
                "prob_adapted": round(float(ad_sc_p[i]), 6),
                "logit_adapted": round(float(ad_sc_l[i]), 6),
            }

        results["arms"][arm] = {
            "seconds": round(time.monotonic() - arm_t0, 2),
            "train_steps": len(arm_log),
            "best_dev_epoch": best_ep,
            "by_epoch": by_epoch,
            "final_step_metrics": arm_log[-1] if arm_log else {},
            "forced_acc_after": forced_retention,
            "forced_delta_pp": {
                "dev": delta_dev,
                "screen": delta_scr,
            },
            "dev": dv_metrics,
            "screen": sc_metrics,
            "dev_platt_screen": dev_platt_screen,
            "adapted_self_dev": adapted_self_dev,
            "adapted_self_screen": adapted_self_screen,
        }
        print(
            _fmt_summary(f"{arm} ep{best_ep} ({results['arms'][arm]['seconds']:.1f}s)", dv_metrics, sc_metrics, (delta_dev, delta_scr)),
            flush=True,
        )
        if adapted_self_screen is not None:
            print(
                f"    -> dev_platt_scr: brier={dev_platt_screen['brier']:.4f} ece={dev_platt_screen['ece']:.4f} | "
                f"adapted_self_scr: brier={adapted_self_screen['brier']:.4f} auroc={adapted_self_screen['auroc']} u2@20={_u2_at(adapted_self_screen, 0.20):+.0f}",
                flush=True,
            )

    (out_dir / "dev_items.jsonl").write_text("\n".join(json.dumps(r) for r in dv_rows) + "\n", encoding="utf-8")
    (out_dir / "screen_items.jsonl").write_text("\n".join(json.dumps(r) for r in sc_rows) + "\n", encoding="utf-8")

    results["total_seconds"] = round(time.monotonic() - t0, 2)
    res_path = out_dir / "results.json"
    res_bytes = json.dumps(results, indent=2, sort_keys=True).encode("utf-8")
    res_path.write_bytes(res_bytes)

    manifest_lines = [f"{_sha256_file(p)}  {p.name}" for p in sorted(out_dir.iterdir()) if p.is_file() and p.name != "SHA256SUMS"]
    (out_dir / "SHA256SUMS").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"TRACK3_V3_DONE {res_path} sha256={_sha256_bytes(res_bytes)[:16]} seconds={results['total_seconds']}")


if __name__ == "__main__":
    main()
