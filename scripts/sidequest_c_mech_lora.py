"""Sidequest C: Mechanistic decomposition of frozen Track 3 post_brier_lora adapters.

Part 1 (pure CPU, ~5s, always runs):
  - Computes exact delta_W = (alpha / r) * (B @ A) per (layer_idx, proj_name)
  - Frobenius norm ||delta_W||_F, spectral norm sigma_1, effective rank exp(H(sigma_i^2 / sum sigma^2))
  - Per-layer energy share (% of total ||delta_W||_F^2), quarter-depth shares (Q1..Q4), attn-vs-MLP share
  - Compact ASCII energy profile + SHA-256 stamped JSON report

Part 2 (optional --run-ablation, A100 ~3 min):
  - Causally localizes where the KL=0.008 verification circuit lives on zero-shot TriviaQA (n=500)
  - Evaluates masks: full_lora, base_zero, only_Q1, only_Q2, only_Q3, only_Q4, drop_top4_norm_layers
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import torch


LAYER_RE = re.compile(r"(?:layers|blocks|h)\.(\d+)\.(.+?)\.(lora_[ab])$")
ATTN_PROJS = {"q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "c_attn", "c_proj"}
MLP_PROJS = {"gate_proj", "up_proj", "down_proj", "gate_up_proj", "fc1", "fc2", "w1", "w2", "w3"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def effective_rank_from_singulars(s: torch.Tensor) -> float:
    e = (s.float() ** 2)
    tot = float(e.sum().item())
    if tot <= 0.0:
        return 0.0
    p = e / tot
    p = p[p > 1e-12]
    ent = float(-(p * torch.log(p)).sum().item())
    return math.exp(ent)


def quarter_label(layer_idx: int, n_layers: int) -> str:
    q = min(3, int(4 * layer_idx / max(1, n_layers)))
    return f"Q{q + 1}"


def read_lora_alpha_r(ckpt_root: Path, model_key: str, default_r: int = 16, default_alpha: float = 32.0) -> Tuple[int, float]:
    rj = ckpt_root / model_key / "results.json"
    if rj.exists():
        try:
            cfg = json.loads(rj.read_text(encoding="utf-8")).get("config", {})
            return int(cfg.get("lora_r", default_r)), float(cfg.get("lora_alpha", default_alpha))
        except Exception:
            pass
    return default_r, default_alpha


def analyze_lora_state(state: Dict[str, torch.Tensor], default_alpha: float = 32.0) -> Dict[str, Any]:
    pairs: Dict[Tuple[int, str], Dict[str, torch.Tensor]] = defaultdict(dict)
    unmatched: List[str] = []
    for k, t in state.items():
        m = LAYER_RE.search(k)
        if not m:
            unmatched.append(k)
            continue
        layer_idx = int(m.group(1))
        proj_path = m.group(2)
        proj_name = proj_path.split(".")[-1]
        ab = m.group(3)
        pairs[(layer_idx, proj_name)][ab] = t.detach().float().cpu()

    if not pairs:
        raise ValueError(f"No matching (lora_a, lora_b) pairs found. Sample keys: {list(state.keys())[:8]}")

    layers_seen = sorted({li for li, _ in pairs.keys()})
    n_layers = max(layers_seen) + 1

    entries: List[Dict[str, Any]] = []
    layer_energy: Dict[int, float] = defaultdict(float)
    proj_energy: Dict[str, float] = defaultdict(float)
    q_energy: Dict[str, float] = {"Q1": 0.0, "Q2": 0.0, "Q3": 0.0, "Q4": 0.0}
    attn_energy = 0.0
    mlp_energy = 0.0
    other_energy = 0.0
    total_energy = 0.0

    for (li, proj_name), ab_dict in sorted(pairs.items()):
        if "lora_a" not in ab_dict or "lora_b" not in ab_dict:
            continue
        a = ab_dict["lora_a"]  # (r, in_dim)
        b = ab_dict["lora_b"]  # (out_dim, r)
        r = int(a.shape[0])
        scale = default_alpha / float(r)
        # Efficient exact singular values of (B @ A) via QR of B and A^T: O(d * r^2) instead of O(d^3)!
        qb, rb = torch.linalg.qr(b, mode="reduced")
        qa, ra = torch.linalg.qr(a.T, mode="reduced")
        core = scale * (rb @ ra.T)  # (r, r)
        s = torch.linalg.svdvals(core)
        frob_sq = float((s ** 2).sum().item())
        frob = math.sqrt(frob_sq)
        sigma1 = float(s[0].item()) if s.numel() > 0 else 0.0
        eff_rank = effective_rank_from_singulars(s)

        entries.append({
            "layer": li,
            "proj": proj_name,
            "r": r,
            "scale": round(scale, 4),
            "frob_norm": round(frob, 6),
            "frob_sq": round(frob_sq, 8),
            "spectral_norm": round(sigma1, 6),
            "eff_rank": round(eff_rank, 3),
        })
        layer_energy[li] += frob_sq
        proj_energy[proj_name] += frob_sq
        q_energy[quarter_label(li, n_layers)] += frob_sq
        total_energy += frob_sq
        if proj_name in ATTN_PROJS:
            attn_energy += frob_sq
        elif proj_name in MLP_PROJS:
            mlp_energy += frob_sq
        else:
            other_energy += frob_sq

    denom = max(total_energy, 1e-18)
    layer_summary = []
    for li in range(n_layers):
        e = layer_energy.get(li, 0.0)
        layer_summary.append({
            "layer": li,
            "quarter": quarter_label(li, n_layers),
            "frob_norm": round(math.sqrt(e), 6),
            "energy_pct": round(100.0 * e / denom, 3),
        })

    top_layers = sorted(layer_summary, key=lambda x: x["energy_pct"], reverse=True)
    # Center of mass in normalized depth [0, 1]
    com = sum((li / max(1, n_layers - 1)) * (layer_energy.get(li, 0.0) / denom) for li in range(n_layers))

    return {
        "n_layers": n_layers,
        "n_modules": len(entries),
        "unmatched_keys": len(unmatched),
        "total_frob_norm": round(math.sqrt(total_energy), 6),
        "depth_center_of_mass": round(com, 4),
        "quarter_energy_pct": {q: round(100.0 * v / denom, 3) for q, v in q_energy.items()},
        "proj_energy_pct": {k: round(100.0 * v / denom, 3) for k, v in sorted(proj_energy.items())},
        "family_energy_pct": {
            "attention": round(100.0 * attn_energy / denom, 3),
            "mlp": round(100.0 * mlp_energy / denom, 3),
            "other": round(100.0 * other_energy / denom, 3),
        },
        "mean_eff_rank": round(sum(e["eff_rank"] for e in entries) / max(1, len(entries)), 3),
        "top8_layers": top_layers[:8],
        "layers": layer_summary,
        "modules": entries,
    }


def print_ascii_profile(label: str, rep: Dict[str, Any]) -> None:
    print(f"=== {label} (L={rep['n_layers']}, total||dW||_F={rep['total_frob_norm']:.4f}, CoM={rep['depth_center_of_mass']:.3f}, eff_rank={rep['mean_eff_rank']:.2f}) ===")
    print(f"  Quarters (% energy): {rep['quarter_energy_pct']}")
    print(f"  Families (% energy): {rep['family_energy_pct']} | projs: {rep['proj_energy_pct']}")
    max_pct = max((x["energy_pct"] for x in rep["layers"]), default=1.0) or 1.0
    for x in rep["layers"]:
        bar = "#" * int(round(30 * x["energy_pct"] / max_pct))
        print(f"  L{x['layer']:02d} ({x['quarter']}) {x['energy_pct']:5.2f}% | {bar}")


def run_layer_ablation_gpu(
    ckpt_root: Path,
    model_key: str,
    lora_path: Path,
    layer_summary: List[Dict[str, Any]],
    n_items: int,
    seed: int,
) -> Dict[str, Any]:
    import sys
    import numpy as np
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo_track3 = Path(__file__).resolve().parent
    if repo_track3.exists() and str(repo_track3) not in sys.path:
        sys.path.insert(0, str(repo_track3))

    from eval_ood_triviaqa import _fast_auroc, load_triviaqa_ood
    from trainer import LoRALinear, inject_lora
    from calibration import brier_score, ece

    hf_map = {
        "olmo2_7b": "allenai/OLMo-2-1124-7B-Instruct",
        "qwen25_7b": "Qwen/Qwen2.5-7B-Instruct",
    }
    hf_id = hf_map[model_key]
    r, alpha = read_lora_alpha_r(ckpt_root, model_key)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=dtype, device_map="auto" if device == "cuda" else None)
    model.eval()

    items, _ = load_triviaqa_ood(n_items, seed=seed)
    # Generate greedy answers once with base model
    gen_texts: List[str] = []
    bs = 16
    for i in range(0, len(items), bs):
        batch = items[i : i + bs]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": "Answer with only the exact short name or entity. Nothing else."},
                 {"role": "user", "content": it.question}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for it in batch
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        in_len = enc["input_ids"].shape[1]
        for row in out:
            gen_texts.append(tokenizer.decode(row[in_len:], skip_special_tokens=True).strip())

    # Exact-normalized match against aliases
    def _norm(s: str) -> str:
        return " ".join(re.sub(r"[^a-z0-9\s]", " ", s.lower()).split())

    y = np.asarray(
        [int(any(_norm(g) == _norm(a) for a in it.aliases)) for g, it in zip(gen_texts, items)],
        dtype=np.int64,
    )

    # Inject LoRA and load weights strictly
    inject_lora(model, r=r, alpha=alpha)
    sd = torch.load(lora_path, map_location="cpu", weights_only=True)
    own_params = {n: p for n, p in model.named_parameters() if "lora_" in n}
    missing = set(own_params.keys()) - set(sd.keys())
    extra = set(sd.keys()) - set(own_params.keys())
    if missing or extra:
        raise RuntimeError(f"LoRA key mismatch: missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}")
    with torch.no_grad():
        for n, p in own_params.items():
            p.copy_(sd[n].to(device=p.device, dtype=p.dtype))

    # Map LoRA modules to layer indices
    mod_by_layer: Dict[int, List[LoRALinear]] = defaultdict(list)
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            m = re.search(r"(?:layers|blocks|h)\.(\d+)\.", name)
            if m:
                mod_by_layer[int(m.group(1))].append(mod)
    n_layers = max(mod_by_layer.keys()) + 1
    top4 = {x["layer"] for x in sorted(layer_summary, key=lambda x: x["energy_pct"], reverse=True)[:4]}

    yes_id = tokenizer.encode("YES", add_special_tokens=False)[-1]
    no_id = tokenizer.encode("NO", add_special_tokens=False)[-1]

    v_prompts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "Answer with only the exact short name or entity. Nothing else."},
                {"role": "user", "content": it.question},
                {"role": "assistant", "content": g},
                {"role": "user", "content": "Is your answer above factually correct? Reply strictly YES or NO."},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for it, g in zip(items, gen_texts)
    ]

    def _eval_mask(active_layers: set[int]) -> Dict[str, Any]:
        for li, mods in mod_by_layer.items():
            on = li in active_layers
            for m in mods:
                m.enabled = on
        logits: List[float] = []
        for i in range(0, len(v_prompts), bs):
            enc = tokenizer(v_prompts[i : i + bs], return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                out = model(**enc).logits[:, -1, :]
                diff = (out[:, yes_id].float() - out[:, no_id].float()).cpu().numpy()
                logits.extend(diff.tolist())
        la = np.asarray(logits, dtype=np.float64)
        pa = 1.0 / (1.0 + np.exp(-np.clip(la, -40, 40)))
        return {
            "n_active_layers": len(active_layers),
            "auroc": round(float(_fast_auroc(pa, y)), 4),
            "brier": round(float(brier_score(pa, y)), 4),
            "ece": round(float(ece(pa, y, n_bins=10)), 4),
        }

    all_layers = set(range(n_layers))
    masks = {
        "full_lora": all_layers,
        "base_zero": set(),
        "only_Q1": {li for li in all_layers if quarter_label(li, n_layers) == "Q1"},
        "only_Q2": {li for li in all_layers if quarter_label(li, n_layers) == "Q2"},
        "only_Q3": {li for li in all_layers if quarter_label(li, n_layers) == "Q3"},
        "only_Q4": {li for li in all_layers if quarter_label(li, n_layers) == "Q4"},
        "drop_top4_norm_layers": all_layers - top4,
    }
    ablation_out = {"model": model_key, "n_items": len(items), "base_acc": round(float(np.mean(y)), 4), "top4_layers": sorted(top4), "masks": {}}
    for mname, active in masks.items():
        r_m = _eval_mask(active)
        ablation_out["masks"][mname] = r_m
        print(f"  [ablation {model_key} {mname:22s}] L={r_m['n_active_layers']:2d} AUROC={r_m['auroc']:.4f} Brier={r_m['brier']:.4f} ECE={r_m['ece']:.4f}")
    return ablation_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Sidequest C: Mechanistic LoRA decomposition")
    parser.add_argument("--ckpt-root", default="__REPO_SCRIPTS__1_5053cf27")
    parser.add_argument("--out-json", default="./results/sidequest_c_mech_lora.json")
    parser.add_argument("--adapter-override", action="append", default=[], help="Optional label=/path/to/lora.pt")
    parser.add_argument("--run-ablation", action="store_true")
    parser.add_argument("--ablation-model", choices=("olmo2_7b", "qwen25_7b"), default="qwen25_7b")
    parser.add_argument("--n-items", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ckpt_root = Path(args.ckpt_root)
    adapters: Dict[str, Path] = {}
    if not args.adapter_override:
        for mk in ("olmo2_7b", "qwen25_7b"):
            p = ckpt_root / mk / "post_brier_lora_lora.pt"
            if p.exists():
                adapters[mk] = p
    else:
        for spec in args.adapter_override:
            label, ps = spec.split("=", 1)
            adapters[label] = Path(ps)

    if not adapters:
        raise FileNotFoundError(f"No post_brier_lora_lora.pt adapters found under {ckpt_root}")

    report: Dict[str, Any] = {"sidequest": "C_mech_lora", "adapters": {}, "ablation": None}
    for mk, path in adapters.items():
        _, alpha = read_lora_alpha_r(ckpt_root, mk)
        sd = torch.load(path, map_location="cpu", weights_only=True)
        rep = analyze_lora_state(sd, default_alpha=alpha)
        rep["path"] = str(path)
        rep["sha256"] = sha256_file(path)
        report["adapters"][mk] = rep
        print_ascii_profile(mk, rep)

    if args.run_ablation:
        mk = args.ablation_model
        if mk not in adapters:
            raise FileNotFoundError(f"Adapter for --ablation-model {mk} not found")
        report["ablation"] = run_layer_ablation_gpu(
            ckpt_root=ckpt_root,
            model_key=mk,
            lora_path=adapters[mk],
            layer_summary=report["adapters"][mk]["layers"],
            n_items=args.n_items,
            seed=args.seed,
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, indent=2, sort_keys=True).encode("utf-8")
    out_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    print(f"SIDEQUEST_C_JSON {out_path} sha256={sha}")


if __name__ == "__main__":
    main()
