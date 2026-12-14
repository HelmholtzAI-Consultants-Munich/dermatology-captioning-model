from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from ..metrics import baselines
from ..metrics.concept_match import score_batch, score_binary
from ..metrics.reference_points import (bootstrap_interval, discriminative_range,
                                        mean_accepted_caption_score,
                                        mismatched_pairs)

METHODS = ["Concept Match (binary)", "Concept Match (MiniLM)",
           "Concept Match (SapBERT)", "Concept Match (BiomedBERT)",
           "ROUGE-1", "BLEU-1", "Levenshtein distance",
           "BERTScore (DeBERTa)", "BERTScore (BiomedBERT)"]

_BACKENDS = {"Concept Match (MiniLM)": "minilm",
             "Concept Match (SapBERT)": "sapbert",
             "Concept Match (BiomedBERT)": "biomedbert"}

_BASELINES = {"ROUGE-1": "rouge1",
              "BLEU-1": "bleu1",
              "Levenshtein distance": "levenshtein",
              "BERTScore (DeBERTa)": "bertscore_deberta",
              "BERTScore (BiomedBERT)": "bertscore_biomedbert"}


def score_method(name: str, predictions: Sequence[str],
                 references: Sequence[str]) -> List[float]:
    if name == "Concept Match (binary)":
        return [score_binary(p, r) for p, r in zip(predictions, references)]
    if name in _BACKENDS:
        return score_batch(predictions, references, backend=_BACKENDS[name])
    if name in _BASELINES:
        return baselines.score_batch(predictions, references, _BASELINES[name])
    raise KeyError("unknown method: %s" % name)


def discriminative_table(predictions: Sequence[str], references: Sequence[str],
                         methods: Optional[Sequence[str]] = None,
                         replicates: int = 5000,
                         seed: int = 20260819) -> List[Dict[str, object]]:
    methods = list(methods or METHODS)
    shuffled, aligned = mismatched_pairs(predictions, references, seed=seed)
    rows = []
    for name in methods:
        matched = np.asarray(score_method(name, predictions, references), dtype=float)
        mismatched = np.asarray(score_method(name, shuffled, aligned), dtype=float)
        interval = bootstrap_interval(matched - mismatched,
                                      replicates=replicates, seed=seed)
        rows.append({"metric": name,
                     "D": discriminative_range(matched, mismatched),
                     "low": interval["low"],
                     "high": interval["high"],
                     "n": int(matched.size)})
    return sorted(rows, key=lambda row: -row["D"])


def macs_table(predictions: Sequence[str], references: Sequence[str],
               groups: Optional[Sequence] = None,
               methods: Optional[Sequence[str]] = None,
               replicates: int = 5000,
               seed: int = 20260819) -> List[Dict[str, object]]:
    methods = list(methods or METHODS)
    rows = []
    for name in methods:
        scores = score_method(name, predictions, references)
        interval = bootstrap_interval(scores, groups=groups,
                                      replicates=replicates, seed=seed)
        summary = mean_accepted_caption_score(scores)
        rows.append({"metric": name,
                     "macs": summary["macs"],
                     "n": summary["n"],
                     "low": interval["low"],
                     "high": interval["high"]})
    return rows
