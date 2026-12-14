from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np


def discriminative_range(scores_matched: Sequence[float],
                         scores_mismatched: Sequence[float]) -> float:
    return float(np.mean(scores_matched) - np.mean(scores_mismatched))


def mismatched_pairs(predictions: Sequence[str], references: Sequence[str],
                     seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(predictions))
    while len(order) > 1 and any(order == np.arange(len(order))):
        order = rng.permutation(len(predictions))
    return [predictions[i] for i in order], list(references)


def mean_accepted_caption_score(scores: Sequence[float]) -> Dict[str, float]:
    values = list(scores)
    return {"macs": float(np.mean(values)), "n": len(values)}


def bootstrap_interval(values: Sequence[float], groups: Sequence = None,
                       replicates: int = 5000, seed: int = 0,
                       statistic: Callable = np.mean) -> Dict[str, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    if groups is None:
        index = {0: np.arange(len(values))}
        keys = [0]
    else:
        index = {}
        for position, key in enumerate(groups):
            index.setdefault(key, []).append(position)
        index = {k: np.asarray(v) for k, v in index.items()}
        keys = sorted(index)
    draws: List[float] = []
    for _ in range(replicates):
        picked = rng.integers(0, len(keys), len(keys))
        rows = np.concatenate([index[keys[i]] for i in picked])
        draws.append(float(statistic(values[rows])))
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"estimate": float(statistic(values)), "low": float(low), "high": float(high)}


def two_level_bootstrap(first, second, replicates: int = 5000,
                        seed: int = 20260819) -> Dict[str, float]:
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.ndim != 2 or second.ndim != 2:
        raise ValueError("expected runs by items matrices")
    if first.shape[1] != second.shape[1]:
        raise ValueError("both conditions must cover the same items")
    point = float(first.mean(axis=0).mean() - second.mean(axis=0).mean())
    items = first.shape[1]
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates)
    for k in range(replicates):
        picked = rng.integers(0, items, items)
        a = rng.integers(0, first.shape[0], first.shape[0])
        b = rng.integers(0, second.shape[0], second.shape[0])
        draws[k] = (first[np.ix_(a, picked)].mean(axis=0).mean()
                    - second[np.ix_(b, picked)].mean(axis=0).mean())
    low, high = np.percentile(draws, [2.5, 97.5])
    share = float((draws > 0).mean())
    return {"estimate": point, "low": float(low), "high": float(high),
            "p": float(2 * min(share, 1.0 - share))}
