"""Sidequest A (0 GPU, CPU-only): Label-free Saerens EM & Agreement-Moment prior shift on Track 3 JSONLs.

Tests H2 (label-free base-rate prior recalibration) on already-saved Track 3 scored candidate JSONLs:
  - target_3rd_family_scored_cands.jsonl (Llama-3.1-8B-Instruct, blind text-only)
  - olmo_cold_scored_cands.jsonl (OLMo-2-1124-7B-Instruct, cold OOD)
  - qwen_cold_scored_cands.jsonl (Qwen2.5-7B-Instruct, cold OOD)

Strictly zero labels and zero target tuning in EM / Agreement-Moment estimation.
Reports finite add-one Monte Carlo p-values (never 0.0; printed as p < 1e-4 when at floor).
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import string
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


DEFAULT_SOURCE_PRIORS: Dict[str, float] = {
    "olmo2_7b": 0.1037,
    "qwen25_7b": 0.0875,
}
DEFAULT_TRAIN_PRIORS: Dict[str, float] = {
    "olmo2_7b": 0.1208,
    "qwen25_7b": 0.1145,
}
TARGET_FILES: Dict[str, str] = {
    "blackbox_llama31_8b": "target_3rd_family_scored_cands.jsonl",
    "cold_olmo2_7b": "olmo_cold_scored_cands.jsonl",
    "cold_qwen25_7b": "qwen_cold_scored_cands.jsonl",
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def canon(text: str) -> str:
    s = text.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())


def brier_score(y: Sequence[float], p: Sequence[float]) -> float:
    ya = np.asarray(y, dtype=np.float64)
    pa = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    return float(np.mean((pa - ya) ** 2))


def ece(y: Sequence[float], p: Sequence[float], n_bins: int = 10) -> float:
    ya = np.asarray(y, dtype=np.float64)
    pa = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    n = len(ya)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (pa >= lo) & (pa <= hi) if i == n_bins - 1 else (pa >= lo) & (pa < hi)
        if np.any(mask):
            total += (np.sum(mask) / n) * abs(float(np.mean(ya[mask])) - float(np.mean(pa[mask])))
    return float(total)


def auroc(y: Sequence[float], s: Sequence[float]) -> float | None:
    ya = np.asarray(y, dtype=np.float64)
    sa = np.asarray(s, dtype=np.float64)
    n_pos = int(np.sum(ya == 1))
    n_neg = int(np.sum(ya == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(sa, kind="mergesort")
    ranks = np.empty(len(sa), dtype=np.float64)
    i = 0
    while i < len(sa):
        j = i
        while j + 1 < len(sa) and sa[order[j + 1]] == sa[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    pos_rank_sum = float(np.sum(ranks[ya == 1]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bayes_utility(y: Sequence[float], p: Sequence[float], penalty: float = 2.0) -> Dict[str, Any]:
    ya = np.asarray(y, dtype=np.float64)
    pa = np.asarray(p, dtype=np.float64)
    tau = penalty / (1.0 + penalty)
    act = pa >= tau
    n = len(ya)
    attempts = int(np.sum(act))
    correct = int(np.sum(ya[act] == 1)) if attempts > 0 else 0
    wrong = attempts - correct
    total_u = float(correct - penalty * wrong)
    return {
        "tau": round(tau, 6),
        "attempts": attempts,
        "correct": correct,
        "wrong": wrong,
        "coverage": round(attempts / n, 4) if n > 0 else 0.0,
        "precision": round(correct / attempts, 4) if attempts > 0 else 0.0,
        "total_u": round(total_u, 2),
        "mean_u": round(total_u / n, 4) if n > 0 else 0.0,
    }


def u2_vec(y: Sequence[float], p: Sequence[float], penalty: float = 2.0) -> np.ndarray:
    ya = np.asarray(y, dtype=np.float64)
    pa = np.asarray(p, dtype=np.float64)
    tau = penalty / (1.0 + penalty)
    act = pa >= tau
    return np.where(act, np.where(ya == 1, 1.0, -penalty), 0.0)


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
    is_sum: bool = False,
) -> Dict[str, Any]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    diff = aa - bb
    n = len(diff)
    rng = np.random.default_rng(seed)
    # Chunked to keep peak RAM small even for large N
    samples = np.empty(n_boot, dtype=np.float64)
    chunk = 2000
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(m, n))
        samples[start : start + m] = diff[idx].sum(axis=1) if is_sum else diff[idx].mean(axis=1)
    point = float(diff.sum() if is_sum else diff.mean())
    lo, hi = np.percentile(samples, [2.5, 97.5])
    p_le0 = (int(np.sum(samples <= 0.0)) + 1) / (n_boot + 1)
    p_ge0 = (int(np.sum(samples >= 0.0)) + 1) / (n_boot + 1)
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "point": round(point, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_two_sided": round(float(p_two), 6),
        "p_display": "p < 1e-4" if p_two <= 2.0 / (n_boot + 1) and int(min(np.sum(samples <= 0.0), np.sum(samples >= 0.0))) == 0 else f"p={p_two:.4g}",
    }


def saerens_em_prior_shift(
    scores: Sequence[float],
    pi_source: float,
    is_logits: bool = True,
    max_iter: int = 200,
    tol: float = 1e-7,
    clip_pi: Tuple[float, float] = (0.02, 0.98),
    eps: float = 1e-6,
) -> Tuple[float, np.ndarray]:
    arr = np.asarray(scores, dtype=np.float64)
    p_src = _sigmoid(arr) if is_logits else np.clip(arr, eps, 1.0 - eps)
    pi_s = float(np.clip(pi_source, eps, 1.0 - eps))
    pi_t = pi_s
    for _ in range(max_iter):
        num = (pi_t / pi_s) * p_src
        den = num + ((1.0 - pi_t) / (1.0 - pi_s)) * (1.0 - p_src)
        p_adj = np.clip(num / np.maximum(den, eps), eps, 1.0 - eps)
        pi_new = float(np.clip(np.mean(p_adj), clip_pi[0], clip_pi[1]))
        if abs(pi_new - pi_t) < tol:
            pi_t = pi_new
            break
        pi_t = pi_new
    num = (pi_t / pi_s) * p_src
    den = num + ((1.0 - pi_t) / (1.0 - pi_s)) * (1.0 - p_src)
    p_adj = np.clip(num / np.maximum(den, eps), eps, 1.0 - eps)
    return float(pi_t), p_adj


def shift_logits_to_prior(
    scores: Sequence[float],
    pi_source: float,
    pi_target: float,
    is_logits: bool = True,
    eps: float = 1e-6,
) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    z = arr if is_logits else _logit(arr, eps=eps)
    pt = max(eps, min(1.0 - eps, pi_target))
    ps = max(eps, min(1.0 - eps, pi_source))
    delta = math.log((pt / (1.0 - pt)) / (ps / (1.0 - ps)))
    return _sigmoid(z + delta)


def agreement_moment_prior(
    cluster_sizes_list: Sequence[Sequence[int]],
    k_cands: int,
    clip_pi: Tuple[float, float] = (0.05, 0.98),
) -> Tuple[float, float]:
    if not cluster_sizes_list or k_cands < 2:
        return 0.0, 0.5
    agrees = []
    denom = float(k_cands * (k_cands - 1))
    for sizes in cluster_sizes_list:
        pair_hits = sum(max(0, int(c) - 1) for c in sizes)
        agrees.append(pair_hits / denom)
    a_bar = float(np.mean(agrees))
    pi_hat = float(np.clip(math.sqrt(max(0.0, a_bar)), clip_pi[0], clip_pi[1]))
    return a_bar, pi_hat


def infer_domain(item_id: str) -> str:
    iid = str(item_id).lower()
    if iid.startswith("cap-") or "capital" in iid:
        return "national_capitals"
    if iid.startswith("elem-") or "element" in iid:
        return "chemical_elements"
    return "triviaqa_val"


def load_source_priors(ckpt_root: Path, prior_key: str = "screen") -> Dict[str, float]:
    priors = dict(DEFAULT_TRAIN_PRIORS if prior_key == "train" else DEFAULT_SOURCE_PRIORS)
    for who in ("olmo2_7b", "qwen25_7b"):
        rj = ckpt_root / who / "results.json"
        if rj.exists():
            try:
                data = json.loads(rj.read_text(encoding="utf-8"))
                ba = data.get("base_acc", {})
                if isinstance(ba, dict) and prior_key in ba:
                    priors[who] = float(ba[prior_key])
            except Exception:
                pass
    return priors


def extract_sc8(rows: Sequence[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[int]], int]:
    """Return (greedy_y, sc_y, sc_conf, cluster_sizes_list, k_cands)."""
    n = len(rows)
    greedy_y = np.zeros(n, dtype=np.int64)
    sc_y = np.zeros(n, dtype=np.int64)
    sc_conf = np.zeros(n, dtype=np.float64)
    cluster_sizes_list: List[List[int]] = []
    k_cands = max(len(r["candidates"]) for r in rows) if rows else 0
    for i, r in enumerate(rows):
        cs = r["candidates"]
        greedy_y[i] = int(cs[0]["correct"])
        counts: Counter[str] = Counter()
        keys: List[str] = []
        for c in cs:
            ck = canon(str(c["text"]))
            valid = bool(c.get("finished", 1)) and bool(ck)
            keys.append(ck if valid else "")
            if valid:
                counts[ck] += 1
        row_sizes = [counts[k] if k else 1 for k in keys]
        cluster_sizes_list.append(row_sizes)
        if not counts:
            best_j = min(range(len(cs)), key=lambda j: (float(cs[j].get("sum_nll", 0.0)), j))
            sc_y[i] = int(cs[best_j]["correct"])
            sc_conf[i] = 0.0
        else:
            best_key = max(
                counts.keys(),
                key=lambda k: (counts[k], -min(float(cs[j].get("sum_nll", 0.0)) for j in range(len(cs)) if keys[j] == k)),
            )
            best_j = min((j for j in range(len(cs)) if keys[j] == best_key), key=lambda j: (float(cs[j].get("sum_nll", 0.0)), j))
            sc_y[i] = int(cs[best_j]["correct"])
            sc_conf[i] = float(counts[best_key]) / float(len(cs))
    return greedy_y, sc_y, sc_conf, cluster_sizes_list, k_cands


def evaluate_split(
    rows: Sequence[Dict[str, Any]],
    priors: Dict[str, float],
    n_boot: int,
    seed: int,
    run_saerens_on_all_cands: bool = True,
) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    greedy_y, sc_y, sc_conf, cluster_sizes_list, k_cands = extract_sc8(rows)
    sc_agree, pi_agree = agreement_moment_prior(cluster_sizes_list, k_cands)

    # Discover available post_brier_lora verifiers in this JSONL
    available_who = [
        who
        for who in ("olmo2_7b", "qwen25_7b")
        if who in rows[0]["candidates"][0].get("scores", {})
        and "post_brier_lora" in rows[0]["candidates"][0]["scores"][who]
    ]

    def _get_mat(who: str, field: str) -> np.ndarray:
        return np.asarray(
            [[float(c["scores"][who]["post_brier_lora"][field]) for c in r["candidates"]] for r in rows],
            dtype=np.float64,
        )

    def _eval_vec(y: np.ndarray, p: np.ndarray) -> Dict[str, Any]:
        auc = auroc(y, p)
        return {
            "auroc": round(auc, 4) if auc is not None else None,
            "brier": round(brier_score(y, p), 4),
            "ece": round(ece(y, p, n_bins=10), 4),
            "u2_two_thirds": bayes_utility(y, p, penalty=2.0),
        }

    pi_true_greedy = float(np.mean(greedy_y))
    all_y = np.asarray([[int(c["correct"]) for c in r["candidates"]] for r in rows], dtype=np.int64)
    oracle_y = np.max(all_y, axis=1)

    res: Dict[str, Any] = {
        "n": n,
        "k_cands": k_cands,
        "pi_true_greedy": round(pi_true_greedy, 4),
        "pi_true_all_cands": round(float(np.mean(all_y)), 4),
        "oracle_at_k": round(float(np.mean(oracle_y)), 4),
        "mean_pairwise_agree": round(sc_agree, 4),
        "pi_agree_hat": round(pi_agree, 4),
        "baselines": {
            "greedy_always_answer": bayes_utility(greedy_y, np.ones(n), penalty=2.0),
            "sc8_majority_vote": bayes_utility(sc_y, sc_conf, penalty=2.0),
            "sc8_acc": round(float(np.mean(sc_y)), 4),
        },
        "verifiers": {},
        "bo8": {},
        "bootstrap_u2_vs_baselines": {},
    }

    per_who_raw_mat: Dict[str, np.ndarray] = {}
    per_who_em_mat: Dict[str, np.ndarray] = {}
    per_who_ag_mat: Dict[str, np.ndarray] = {}
    per_who_logit_mat: Dict[str, np.ndarray] = {}
    per_who_pi_em: Dict[str, float] = {}

    for who in available_who:
        l_mat = _get_mat(who, "logit")
        p_raw_mat = _get_mat(who, "prob")
        pi_src = priors[who]
        # Fit EM strictly on unlabeled pool (all K candidates or greedy draw 0)
        fit_vec = l_mat.reshape(-1) if run_saerens_on_all_cands else l_mat[:, 0]
        pi_em, _ = saerens_em_prior_shift(fit_vec, pi_source=pi_src, is_logits=True)
        p_em_mat = shift_logits_to_prior(l_mat, pi_source=pi_src, pi_target=pi_em, is_logits=True)
        p_ag_mat = shift_logits_to_prior(l_mat, pi_source=pi_src, pi_target=pi_agree, is_logits=True)

        per_who_raw_mat[who] = p_raw_mat
        per_who_em_mat[who] = p_em_mat
        per_who_ag_mat[who] = p_ag_mat
        per_who_logit_mat[who] = l_mat
        per_who_pi_em[who] = pi_em

        short = "olmo_lora" if who == "olmo2_7b" else "qwen_lora"
        res["verifiers"][short] = {
            "pi_source": round(pi_src, 4),
            "pi_em_hat": round(pi_em, 4),
            "pi_agree_hat": round(pi_agree, 4),
            "greedy_raw": _eval_vec(greedy_y, p_raw_mat[:, 0]),
            "greedy_saerens_em": _eval_vec(greedy_y, p_em_mat[:, 0]),
            "greedy_agree_em": _eval_vec(greedy_y, p_ag_mat[:, 0]),
        }

    # Build weight-free external ensemble if both verifiers are present
    named_mats: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for who in available_who:
        short = "olmo_lora" if who == "olmo2_7b" else "qwen_lora"
        named_mats[short] = (per_who_raw_mat[who], per_who_em_mat[who], per_who_ag_mat[who])

    if len(available_who) == 2:
        ens_raw = 0.5 * (per_who_raw_mat["olmo2_7b"] + per_who_raw_mat["qwen25_7b"])
        ens_em = 0.5 * (per_who_em_mat["olmo2_7b"] + per_who_em_mat["qwen25_7b"])
        ens_ag = 0.5 * (per_who_ag_mat["olmo2_7b"] + per_who_ag_mat["qwen25_7b"])
        # Also test Saerens EM applied to the raw ensemble average itself
        pi_ens_em, _ = saerens_em_prior_shift(
            (ens_raw.reshape(-1) if run_saerens_on_all_cands else ens_raw[:, 0]),
            pi_source=0.5 * (priors["olmo2_7b"] + priors["qwen25_7b"]),
            is_logits=False,
        )
        ens_direct_em = shift_logits_to_prior(
            ens_raw,
            pi_source=0.5 * (priors["olmo2_7b"] + priors["qwen25_7b"]),
            pi_target=pi_ens_em,
            is_logits=False,
        )
        named_mats["ens_lora"] = (ens_raw, ens_em, ens_ag)
        res["verifiers"]["ens_lora"] = {
            "pi_source": round(0.5 * (priors["olmo2_7b"] + priors["qwen25_7b"]), 4),
            "pi_em_hat_avg": round(0.5 * (per_who_pi_em["olmo2_7b"] + per_who_pi_em["qwen25_7b"]), 4),
            "pi_em_hat_direct": round(pi_ens_em, 4),
            "greedy_raw": _eval_vec(greedy_y, ens_raw[:, 0]),
            "greedy_saerens_em": _eval_vec(greedy_y, ens_em[:, 0]),
            "greedy_direct_saerens_em": _eval_vec(greedy_y, ens_direct_em[:, 0]),
            "greedy_agree_em": _eval_vec(greedy_y, ens_ag[:, 0]),
        }

    # Best-of-8 selection + zero-tuning U_2@2/3 before & after EM
    u2_greedy = u2_vec(greedy_y, np.ones(n), penalty=2.0)
    u2_sc8 = u2_vec(sc_y, sc_conf, penalty=2.0)
    for name, (m_raw, m_em, m_ag) in named_mats.items():
        idxs = np.argmax(m_raw, axis=1)
        chosen_y = all_y[np.arange(n), idxs]
        chosen_raw_p = m_raw[np.arange(n), idxs]
        chosen_em_p = m_em[np.arange(n), idxs]
        chosen_ag_p = m_ag[np.arange(n), idxs]
        res["bo8"][name] = {
            "acc": round(float(np.mean(chosen_y)), 4),
            "raw_u2": bayes_utility(chosen_y, chosen_raw_p, penalty=2.0),
            "saerens_em_u2": bayes_utility(chosen_y, chosen_em_p, penalty=2.0),
            "agree_em_u2": bayes_utility(chosen_y, chosen_ag_p, penalty=2.0),
        }
        u2_em = u2_vec(chosen_y, chosen_em_p, penalty=2.0)
        u2_ag = u2_vec(chosen_y, chosen_ag_p, penalty=2.0)
        u2_raw = u2_vec(chosen_y, chosen_raw_p, penalty=2.0)
        res["bootstrap_u2_vs_baselines"][name] = {
            "saerens_em_minus_raw": paired_bootstrap_ci(u2_em, u2_raw, n_boot=n_boot, seed=seed, is_sum=True),
            "saerens_em_minus_greedy": paired_bootstrap_ci(u2_em, u2_greedy, n_boot=n_boot, seed=seed, is_sum=True),
            "saerens_em_minus_sc8": paired_bootstrap_ci(u2_em, u2_sc8, n_boot=n_boot, seed=seed, is_sum=True),
            "agree_em_minus_sc8": paired_bootstrap_ci(u2_ag, u2_sc8, n_boot=n_boot, seed=seed, is_sum=True),
        }

    # Check EM on greedy draw 0 vs SC@8 and greedy
    return res


def discover_jsonls(ckpt_root: Path) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    for label, fname in TARGET_FILES.items():
        hits = sorted(ckpt_root.rglob(fname))
        if hits:
            found[label] = hits[-1]
    return found


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Sidequest A: Saerens EM & Agreement-Moment on Track 3 JSONLs")
    parser.add_argument("--ckpt-root", default="__REPO_SCRIPTS__1_5053cf27")
    parser.add_argument("--out-json", default="./results/sidequest_a_saerens_track3.json")
    parser.add_argument("--prior-key", choices=("screen", "train"), default="screen")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jsonl-override", action="append", default=[], help="Optional label=/path/to/file.jsonl")
    args = parser.parse_args()

    ckpt_root = Path(args.ckpt_root)
    priors = load_source_priors(ckpt_root, prior_key=args.prior_key)
    sources = discover_jsonls(ckpt_root) if ckpt_root.exists() else {}
    for spec in args.jsonl_override:
        label, path_s = spec.split("=", 1)
        sources[label] = Path(path_s)

    if not sources:
        raise FileNotFoundError(f"No Track 3 scored candidate JSONLs found under {ckpt_root}")

    report: Dict[str, Any] = {
        "sidequest": "A_saerens_em_track3",
        "prior_key": args.prior_key,
        "source_priors": priors,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "files": {},
        "results": {},
    }

    for label, path in sources.items():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        report["files"][label] = {"path": str(path), "n": len(rows), "sha256": sha256_file(path)}
        by_dom: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            d = infer_domain(r.get("item_id", ""))
            by_dom.setdefault(d, []).append(r)

        split_map: Dict[str, List[Dict[str, Any]]] = {}
        for d in sorted(by_dom.keys()):
            split_map[d] = by_dom[d]
        if "national_capitals" in by_dom and "chemical_elements" in by_dom and len(by_dom) > 2:
            split_map["cold_combined"] = by_dom["national_capitals"] + by_dom["chemical_elements"]
        split_map["all_combined"] = rows

        label_res: Dict[str, Any] = {}
        for sname, srows in split_map.items():
            ev = evaluate_split(srows, priors=priors, n_boot=args.n_boot, seed=args.seed)
            label_res[sname] = ev
            if "baselines" in ev:
                b = ev["baselines"]
                print(
                    f"[{label} | {sname} n={ev['n']} pi_true={ev['pi_true_greedy']:.3f} pi_agree={ev['pi_agree_hat']:.3f}] "
                    f"greedy_U2={b['greedy_always_answer']['total_u']:+.0f} sc8_U2={b['sc8_majority_vote']['total_u']:+.0f}"
                )
                for vn, vv in ev["verifiers"].items():
                    gr = vv["greedy_raw"]
                    ge = vv["greedy_saerens_em"]
                    ga = vv["greedy_agree_em"]
                    pi_em = vv.get("pi_em_hat", vv.get("pi_em_hat_avg"))
                    bo = ev["bo8"][vn]
                    bt = ev["bootstrap_u2_vs_baselines"][vn]
                    print(
                        f"  {vn:9s} pi_em={pi_em:.3f} | "
                        f"ECE {gr['ece']:.4f}->{ge['ece']:.4f}(EM)/{ga['ece']:.4f}(ag) | "
                        f"AUROC {gr['auroc']}->{ge['auroc']} | "
                        f"Bo8 U2 {bo['raw_u2']['total_u']:+.0f}->{bo['saerens_em_u2']['total_u']:+.0f}(EM)/{bo['agree_em_u2']['total_u']:+.0f}(ag) "
                        f"[EM-SC8={bt['saerens_em_minus_sc8']['point']:+.0f} {bt['saerens_em_minus_sc8']['p_display']}]"
                    )
        report["results"][label] = label_res

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, indent=2, sort_keys=True).encode("utf-8")
    out_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    print(f"SIDEQUEST_A_JSON {out_path} sha256={sha}")


if __name__ == "__main__":
    main()
