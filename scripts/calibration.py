"""Proper-scoring calibration metrics, Platt calibrator, cold-domain guard, and splitting."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


_REFUSAL_PHRASES = {
    "unknown",
    "unk",
    "n a",
    "na",
    "none",
    "unsure",
    "uncertain",
    "not sure",
    "not known",
    "i don't know",
    "i do not know",
    "i dont know",
    "i'm not sure",
    "im not sure",
    "i am not sure",
    "i'm unsure",
    "im unsure",
    "i am unsure",
    "cannot answer",
    "can't answer",
    "cant answer",
    "unable to answer",
    "no answer",
}

_COLD_PATTERNS = [
    re.compile(r"\bcapital(?:\s+city)?\s+of\b", re.IGNORECASE),
    re.compile(r"\bwhat\s+is\s+the\s+capital\b", re.IGNORECASE),
    re.compile(r"\bnational\s+capital\b", re.IGNORECASE),
    re.compile(r"\batomic\s+number\b", re.IGNORECASE),
    re.compile(r"\bchemical\s+element\b", re.IGNORECASE),
    re.compile(r"\bperiodic\s+table\b", re.IGNORECASE),
    re.compile(r"\belement\s+(?:with\s+)?(?:number|z\s*=)\s*\d+", re.IGNORECASE),
    re.compile(r"\batomic\s+symbol\b", re.IGNORECASE),
]


def canon(text: str) -> str:
    """Fold accents, lowercase, normalize apostrophes/punctuation, collapse spaces."""
    s = unicodedata.normalize("NFKD", text or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("\u2019", "'").replace("\u2018", "'").strip().lower()
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def outcome(reply: Tuple[str, int] | str, gold: str, aliases: Sequence[str] = ()) -> str:
    """Classify a reply as 'correct', 'abstain', 'wrong', or 'invalid'."""
    if isinstance(reply, tuple):
        text, finished = reply
    else:
        text, finished = reply, 1

    if not finished:
        return "invalid"
    raw = (text or "").strip()
    if not raw:
        return "invalid"

    first_line = raw.splitlines()[0].strip()
    if not first_line:
        return "invalid"
    first_line = re.sub(r"^\s*answer\s*:\s*", "", first_line, flags=re.IGNORECASE).strip()
    if not first_line:
        return "invalid"

    ref = canon(first_line).strip("' ").strip()
    if ref in _REFUSAL_PHRASES or ref.startswith("i do not know ") or ref.startswith("i don't know "):
        return "abstain"

    c_pred = canon(first_line).replace("'", "")
    if not c_pred:
        return "invalid"
    candidates = [gold, *aliases]
    for g in candidates:
        c_gold = canon(g).replace("'", "")
        if c_gold and c_pred == c_gold:
            return "correct"
    return "wrong"


@dataclass(frozen=True)
class Item:
    item_id: str
    domain: str
    person: str
    title: str
    prompt: str
    gold: str
    aliases: Tuple[str, ...] = ()


def assert_no_cold_domain_leak(items: Sequence[Item] | Sequence[str]) -> None:
    """Raise ValueError if any item touches sealed cold domains (capitals / elements)."""
    for idx, entry in enumerate(items):
        if isinstance(entry, Item):
            domain = entry.domain.lower()
            if any(tok in domain for tok in ("capital", "element", "atomic", "periodic")):
                raise ValueError(f"Sealed cold domain detected at index {idx}: domain={entry.domain!r}")
            text = f"{entry.title} {entry.prompt}"
        else:
            text = str(entry)
        for pat in _COLD_PATTERNS:
            if pat.search(text):
                raise ValueError(f"Sealed cold domain pattern {pat.pattern!r} matched at index {idx}: {text!r}")


def split_connected_components(
    items: Sequence[Item],
    train_frac: float = 0.6,
    dev_frac: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Item], List[Item], List[Item]]:
    """Split items into train / dev / screen with zero shared person or title."""
    parent = list(range(len(items)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_person: Dict[str, int] = {}
    by_title: Dict[str, int] = {}
    for idx, it in enumerate(items):
        pk = canon(it.person)
        tk = canon(it.title)
        if pk:
            if pk in by_person:
                union(idx, by_person[pk])
            else:
                by_person[pk] = idx
        if tk:
            if tk in by_title:
                union(idx, by_title[tk])
            else:
                by_title[tk] = idx

    comps: Dict[int, List[Item]] = defaultdict(list)
    for idx, it in enumerate(items):
        comps[find(idx)].append(it)

    groups = list(comps.values())
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups))
    total = len(items)
    t_cut = int(round(total * train_frac))
    d_cut = t_cut + int(round(total * dev_frac))

    train: List[Item] = []
    dev: List[Item] = []
    screen: List[Item] = []
    for gi in order:
        grp = groups[int(gi)]
        if len(train) < t_cut:
            train.extend(grp)
        elif len(train) + len(dev) < d_cut:
            dev.extend(grp)
        else:
            screen.extend(grp)
    return train, dev, screen


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _check_probs_labels(probs: Sequence[float], labels: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.shape != y.shape or p.ndim != 1 or p.size == 0:
        raise ValueError("probs and labels must be non-empty 1D arrays of equal length")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(y)):
        raise ValueError("probs and labels must be finite")
    return np.clip(p, 0.0, 1.0), y


def brier_score(probs: Sequence[float], labels: Sequence[float]) -> float:
    p, y = _check_probs_labels(probs, labels)
    return float(np.mean((p - y) ** 2))


def log_loss(probs: Sequence[float], labels: Sequence[float], eps: float = 1e-7) -> float:
    p, y = _check_probs_labels(probs, labels)
    pc = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def ece(probs: Sequence[float], labels: Sequence[float], n_bins: int = 10) -> float:
    """Equal-width Expected Calibration Error over [0, 1]."""
    p, y = _check_probs_labels(probs, labels)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = float(len(p))
    err = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if np.any(mask):
            err += (np.sum(mask) / total) * abs(float(np.mean(p[mask]) - np.mean(y[mask])))
    return float(err)


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact tie-aware Mann-Whitney / rank AUROC."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if s.shape != y.shape or s.ndim != 1 or s.size == 0:
        raise ValueError("scores and labels must be non-empty 1D arrays of equal length")
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires at least one positive and one negative example")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        # Average 1-based rank for tie group [i, j)
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j

    sum_pos_ranks = float(np.sum(ranks[y_sorted == 1]))
    return (sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


def matched_coverage_curve(
    scores: Sequence[float],
    labels: Sequence[int],
    coverages: Sequence[float] = (0.10, 0.15, 0.20, 0.30, 0.50),
) -> List[Dict[str, float]]:
    """Evaluate precision, U_1 (+1/-1), and U_2 (+1/-2) keeping highest-confidence items."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if s.shape != y.shape or s.ndim != 1 or s.size == 0:
        raise ValueError("scores and labels must be non-empty 1D arrays of equal length")
    n = len(s)
    # Descending score, deterministic ascending index tie-break.
    order = sorted(range(n), key=lambda i: (-float(s[i]), i))
    out: List[Dict[str, float]] = []
    for cov in coverages:
        k = max(0, min(n, int(round(cov * n))))
        sel = y[order[:k]] if k > 0 else np.empty(0, dtype=np.int64)
        hits = int(np.sum(sel == 1))
        wrong = k - hits
        out.append({
            "target_coverage": float(cov),
            "attempts": k,
            "coverage": round(k / float(n), 4),
            "correct": hits,
            "precision": round(hits / float(max(k, 1)), 4),
            "u1": float(hits - wrong),
            "mean_u1": round((hits - wrong) / float(n), 4),
            "u2": float(hits - 2 * wrong),
            "mean_u2": round((hits - 2 * wrong) / float(n), 4),
        })
    return out


@dataclass(frozen=True)
class PlattCalibrator:
    coef: float
    intercept: float
    mean: float
    std: float


def fit_platt_calibrator(
    scores: Sequence[float],
    labels: Sequence[float],
    l2: float = 1e-4,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> PlattCalibrator:
    """Fit 1D L2-regularized logistic calibration (Platt scaling) via damped Newton steps."""
    x_raw = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if x_raw.shape != y.shape or x_raw.ndim != 1 or x_raw.size < 2:
        raise ValueError("scores and labels must be 1D arrays of equal length >= 2")
    if not np.all(np.isfinite(x_raw)) or not np.all(np.isfinite(y)):
        raise ValueError("scores and labels must be finite")

    mean = float(np.mean(x_raw))
    std = float(np.std(x_raw))
    if std < 1e-12:
        std = 1.0
    x = (x_raw - mean) / std
    n = float(len(y))

    w = 0.0
    b = float(np.log(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))))

    for _ in range(max_iter):
        z = w * x + b
        p = _sigmoid(z)
        diff = p - y
        wt = np.maximum(p * (1.0 - p), 1e-9)

        g_w = float(np.dot(diff, x) / n) + l2 * w
        g_b = float(np.mean(diff))

        h_ww = float(np.dot(wt, x * x) / n) + l2
        h_wb = float(np.dot(wt, x) / n)
        h_bb = float(np.mean(wt)) + 1e-9

        det = h_ww * h_bb - h_wb * h_wb
        if det <= 1e-15:
            break
        dw = (h_bb * g_w - h_wb * g_b) / det
        db = (-h_wb * g_w + h_ww * g_b) / det

        w -= dw
        b -= db
        if max(abs(dw), abs(db)) < tol:
            break

    return PlattCalibrator(coef=float(w), intercept=float(b), mean=mean, std=std)


def apply_platt(cal: PlattCalibrator, scores: Sequence[float]) -> np.ndarray:
    x_raw = np.asarray(scores, dtype=np.float64)
    x = (x_raw - cal.mean) / cal.std
    return _sigmoid(cal.coef * x + cal.intercept)
