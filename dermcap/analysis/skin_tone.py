from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np


def pooled_scores(runs: Sequence[Mapping[str, float]]) -> Tuple[List[str], np.ndarray]:
    if not runs:
        raise ValueError("no runs given")
    ids = sorted(set(runs[0]).intersection(*[set(r) for r in runs[1:]])) if len(runs) > 1 \
        else sorted(runs[0])
    matrix = np.array([[float(run[key]) for key in ids] for run in runs], dtype=float)
    return ids, matrix.mean(axis=0)


def tone_association(tones: Sequence[int], scores: Sequence[float],
                     replicates: int = 5000,
                     seed: int = 20260819) -> Dict[str, object]:
    from scipy.stats import kruskal, spearmanr

    tones = np.asarray(tones)
    scores = np.asarray(scores, dtype=float)
    if tones.size != scores.size:
        raise ValueError("tones and scores must have the same length")
    result = spearmanr(tones, scores)
    levels = sorted(set(tones.tolist()))
    statistic, group_p = kruskal(*[scores[tones == level] for level in levels])
    rng = np.random.default_rng(seed)
    draws: List[float] = []
    for _ in range(replicates):
        picked = rng.integers(0, scores.size, scores.size)
        if len(set(tones[picked].tolist())) < 2:
            continue
        value = spearmanr(tones[picked], scores[picked]).statistic
        if not np.isnan(value):
            draws.append(float(value))
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"rho": float(result.statistic), "p": float(result.pvalue),
            "low": float(low), "high": float(high),
            "kruskal_h": float(statistic), "kruskal_p": float(group_p),
            "per_tone": {int(level): float(scores[tones == level].mean())
                         for level in levels},
            "n_per_tone": {int(level): int((tones == level).sum())
                           for level in levels}}
