#!/usr/bin/env python3
"""Re-score saved Paper #1 v2 `mid_band_post_brier_lora.pt` checkpoints with REAL prompts.

Fixes the blank-prompt bug in `run_v2_mid_band_lora.py`: Track 3 candidate JSONLs
(`_save_cands_jsonl` in `eval_correction_v31.py`) store only `{item_id, gold, candidates}`
and omit the question text. This script reconstructs exact prompts by `item_id` using
`build_cold_items()` + `load_triviaqa_ood()` and ASSERTS 100% non-empty `item_id` coverage
before scoring a single token.

Zero retraining needed (~60-90 s on A100).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch

from eval_cold_ood import build_cold_items
from eval_ood_triviaqa import load_triviaqa_ood
from run_colab import (
    _format_question_prompt,
    _single_token_id,
    score_native_probs,
)
from run_v2_mid_band_lora import (
    DEFAULT_BANDS,
    MODEL_HF_IDS,
    _compare_vs_full_lora,
    _read_jsonl,
    inject_lora_layers,
)
from sidequest_a_saerens_track3 import TARGET_FILES, infer_domain
from trainer import unwrap_lora


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_prompt_lookup(seed: int = 42, tqa_n: int = 1000) -> Dict[str, str]:
    """Reconstruct exact Track 3 item_id -> prompt mapping for cold domains + TriviaQA."""
    lookup: Dict[str, str] = {}
    cold_items = build_cold_items()
    for it in cold_items:
        assert it.prompt and it.prompt.strip(), f"Empty cold prompt for {it.item_id}"
        lookup[str(it.item_id)] = str(it.prompt)

    tqa_items, _ = load_triviaqa_ood(max_items=tqa_n, seed=seed)
    for it in tqa_items:
        assert it.prompt and it.prompt.strip(), f"Empty TriviaQA prompt for {it.item_id}"
        lookup[str(it.item_id)] = str(it.prompt)
    return lookup


def score_rows_with_real_prompts(
    model: torch.nn.Module,
    tokenizer: Any,
    rows: List[Dict[str, Any]],
    prompt_lookup: Dict[str, str],
    yes_id: int,
    no_id: int,
    device: str,
    batch_size: int = 32,
    use_chat_template: bool = True,
) -> np.ndarray:
    flat_recs: List[Dict[str, Any]] = []
    key_to_idx: Dict[Tuple[int, str], int] = {}
    row_offsets: List[List[int]] = []
    missing_ids: List[str] = []

    for i, r in enumerate(rows):
        iid = str(r["item_id"])
        if iid not in prompt_lookup:
            missing_ids.append(iid)
            continue
        raw_prompt = prompt_lookup[iid].strip()
        assert len(raw_prompt) >= 5, f"Suspiciously short prompt for {iid}: {raw_prompt!r}"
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

    if missing_ids:
        raise KeyError(f"Missing {len(missing_ids)} prompts for item_ids (sample: {missing_ids[:8]})")
    assert len(row_offsets) == len(rows)

    flat_p, _ = score_native_probs(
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
    for i, idxs in enumerate(row_offsets):
        for j, u in enumerate(idxs):
            p_mat[i, j] = float(flat_p[u])
    return p_mat


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mid-band-dir", type=Path, required=True, help="Dir containing {olmo2_7b,qwen25_7b}/mid_band_post_brier_lora.pt")
    ap.add_argument("--blackbox-jsonl", type=Path, required=True)
    ap.add_argument("--cold-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["olmo2_7b", "qwen25_7b"])
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    prompt_lookup = build_prompt_lookup(seed=args.seed, tqa_n=1000)
    print(f"Loaded {len(prompt_lookup)} reconstructed prompts (cold + TriviaQA n=1000).", flush=True)

    eval_targets: Dict[str, Path] = {"blackbox_llama31_8b": args.blackbox_jsonl}
    for tkey in ("cold_olmo2_7b", "cold_qwen25_7b"):
        p = args.cold_dir / TARGET_FILES[tkey]
        if p.exists():
            eval_targets[tkey] = p

    # Pre-verify 100% item_id coverage before loading any 7B model!
    for tkey, tpath in eval_targets.items():
        rows = _read_jsonl(tpath)
        missing = [str(r["item_id"]) for r in rows if str(r["item_id"]) not in prompt_lookup]
        if missing:
            raise KeyError(f"[{tkey}] {len(missing)} missing item_ids (sample: {missing[:5]})")
        print(f"  Verified 100% prompt coverage for {tkey}: {len(rows)} rows (ex: {prompt_lookup[str(rows[0]['item_id'])][:60]!r})", flush=True)

    # Also copy in-domain PopQA metrics from original results JSON if present
    orig_path = args.mid_band_dir / "v2_mid_band_lora_results.json"
    orig_models = json.loads(orig_path.read_text(encoding="utf-8")).get("models", {}) if orig_path.exists() else {}

    summary: Dict[str, Any] = {
        "experiment": "paper1_v2_native_mid_band_post_brier_lora_rescored_real_prompts",
        "prompt_coverage_verified": True,
        "bug_fixed": "Reconstructed exact prompts by item_id (candidate JSONLs omit question text)",
        "n_reconstructed_prompts": len(prompt_lookup),
        "models": {},
    }

    for who in args.models:
        ckpt_path = args.mid_band_dir / who / "mid_band_post_brier_lora.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing saved checkpoint: {ckpt_path}")
        lo_l, hi_l = DEFAULT_BANDS[who]
        allowed: Set[int] = set(range(lo_l, hi_l + 1))
        hf_id = MODEL_HF_IDS[who]

        tokenizer = AutoTokenizer.from_pretrained(hf_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        yes_id = _single_token_id(tokenizer, "YES")
        no_id = _single_token_id(tokenizer, "NO")

        model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype).to(device)
        model.eval()
        _, wrapped = inject_lora_layers(model, allowed_layers=allowed, r=args.lora_r, alpha=args.lora_alpha)
        state = torch.load(ckpt_path, map_location="cpu")
        sd = model.state_dict()
        loaded = 0
        for k, v in state.items():
            assert k in sd, f"Unexpected key {k} in {ckpt_path}"
            sd[k].copy_(v.to(device))
            loaded += 1
        assert loaded == len(state) and loaded == len(wrapped) * 2, f"Strict load mismatch: loaded={loaded} wrapped={len(wrapped)}"
        print(f"\n[{who} L{lo_l}-{hi_l}] Strictly loaded {loaded} LoRA tensors from {ckpt_path}", flush=True)

        ood_eval: Dict[str, Any] = {}
        for tkey, tpath in eval_targets.items():
            rows = _read_jsonl(tpath)
            if who not in rows[0]["candidates"][0].get("scores", {}):
                continue
            p_mat = score_rows_with_real_prompts(
                model, tokenizer, rows, prompt_lookup, yes_id, no_id, device, batch_size=args.batch_size, use_chat_template=True
            )
            by_dom: Dict[str, List[int]] = {"all_combined": list(range(len(rows)))}
            for i, r in enumerate(rows):
                by_dom.setdefault(infer_domain(r.get("item_id", "")), []).append(i)
            ood_eval[tkey] = {}
            for dname, idxs in sorted(by_dom.items()):
                sub_rows = [rows[i] for i in idxs]
                res = _compare_vs_full_lora(sub_rows, who, p_mat[idxs], n_boot=args.n_boot, seed=args.seed)
                ood_eval[tkey][dname] = res
                mm, ff = res["mid_band"], res["full_lora_ref"]
                print(
                    f"  {tkey:20s} {dname:18s} n={res['n']:4d} | "
                    f"mid(a={mm['auroc']},e={mm['ece']},u2={mm['bo8_u2']:.0f},bo8={mm['bo8_acc']}) "
                    f"vs full(a={ff['auroc']},e={ff['ece']},u2={ff['bo8_u2']:.0f},bo8={ff['bo8_acc']})",
                    flush=True,
                )

        unwrap_lora(model)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        orig_m = orig_models.get(who, {})
        summary["models"][who] = {
            "model": hf_id,
            "band_layers_inclusive": [lo_l, hi_l],
            "n_loaded_tensors": loaded,
            "best_ep": orig_m.get("best_ep"),
            "by_epoch": orig_m.get("by_epoch"),
            "ood_vs_full_lora": ood_eval,
        }

    summary["total_seconds"] = round(time.monotonic() - t0, 2)
    payload = json.dumps(summary, indent=2).encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(payload)
    print(f"\nRESCORE_MID_BAND_DONE {args.out} sha256={_sha256_bytes(payload)[:16]} bytes={len(payload)} sec={summary['total_seconds']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
