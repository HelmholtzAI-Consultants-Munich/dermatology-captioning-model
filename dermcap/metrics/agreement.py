from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np


def derived_f1(verdicts: Iterable, missing: Sequence) -> Dict[str, float]:
    verdicts = list(verdicts)
    kept = sum(1 for v in verdicts if v == "keep" or v is None)
    removed = sum(1 for v in verdicts if v == "remove")
    added = len(missing)
    precision = 1.0 if kept + removed == 0 else kept / (kept + removed)
    recall = 1.0 if kept + added == 0 else kept / (kept + added)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1,
            "kept": kept, "removed": removed, "added": added,
            "unchanged": removed == 0 and added == 0}


def auc(positive: Sequence[float], negative: Sequence[float]) -> float:
    positive = np.asarray(positive, dtype=float)
    negative = np.asarray(negative, dtype=float)
    if positive.size == 0 or negative.size == 0:
        return float("nan")
    left = positive[:, None]
    right = negative[None, :]
    wins = (left > right).sum() + 0.5 * (left == right).sum()
    return float(wins / (positive.size * negative.size))


def _clusters(groups: Sequence) -> Dict:
    index: Dict = {}
    for position, key in enumerate(groups):
        index.setdefault(key, []).append(position)
    return {k: np.asarray(v) for k, v in index.items()}


def component_roc(similarities: Sequence[float], verdicts: Sequence[str],
                  groups: Sequence, replicates: int = 5000,
                  seed: int = 20260819) -> Dict[str, float]:
    similarities = np.asarray(similarities, dtype=float)
    verdicts = np.asarray(verdicts, dtype=object)
    keep = similarities[verdicts == "keep"]
    remove = similarities[verdicts == "remove"]
    estimate = auc(keep, remove)
    index = _clusters(groups)
    keys = sorted(index)
    rng = np.random.default_rng(seed)
    draws: List[float] = []
    for _ in range(replicates):
        picked = rng.integers(0, len(keys), len(keys))
        rows = np.concatenate([index[keys[i]] for i in picked])
        k = similarities[rows][verdicts[rows] == "keep"]
        r = similarities[rows][verdicts[rows] == "remove"]
        if k.size and r.size:
            draws.append(auc(k, r))
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"auc": estimate, "low": float(low), "high": float(high),
            "mean_kept": float(keep.mean()) if keep.size else float("nan"),
            "mean_removed": float(remove.mean()) if remove.size else float("nan"),
            "n_kept": int(keep.size), "n_removed": int(remove.size)}


def rank_agreement(reference_f1: Sequence[float],
                   scores: Sequence[float]) -> Dict[str, float]:
    from scipy.stats import spearmanr

    result = spearmanr(np.asarray(reference_f1, dtype=float),
                       np.asarray(scores, dtype=float))
    return {"rho": float(result.statistic), "p": float(result.pvalue)}


def rho_difference(reference_f1: Sequence[float], groups: Sequence,
                   first: Sequence[float], second: Sequence[float],
                   replicates: int = 5000, seed: int = 20260819) -> Dict[str, float]:
    from scipy.stats import spearmanr

    reference_f1 = np.asarray(reference_f1, dtype=float)
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    index = _clusters(groups)
    keys = sorted(index)
    rng = np.random.default_rng(seed)
    draws: List[float] = []
    for _ in range(replicates):
        picked = rng.integers(0, len(keys), len(keys))
        rows = np.concatenate([index[keys[i]] for i in picked])
        if np.std(reference_f1[rows]) == 0:
            continue
        a = spearmanr(reference_f1[rows], first[rows]).statistic
        b = spearmanr(reference_f1[rows], second[rows]).statistic
        if np.isnan(a) or np.isnan(b):
            continue
        draws.append(a - b)
    draws = np.asarray(draws, dtype=float)
    low, high = np.percentile(draws, [2.5, 97.5])
    point = (spearmanr(reference_f1, first).statistic
             - spearmanr(reference_f1, second).statistic)
    share = float((draws > 0).mean())
    return {"difference": float(point), "low": float(low), "high": float(high),
            "p": float(2 * min(share, 1.0 - share)), "replicates": int(draws.size)}
