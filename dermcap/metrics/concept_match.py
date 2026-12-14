from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..tagging import components
from ..vocabulary import TAGS
from .embeddings import cosine, get_encoder


def _assign(pred: Sequence[str], ref: Sequence[str], table) -> tuple:
    n = max(len(pred), len(ref))
    if n == 0:
        return 0.0, 0
    if not pred or not ref:
        return 0.0, n
    matrix = np.zeros((len(pred), len(ref)), dtype=np.float32)
    for i, p in enumerate(pred):
        for j, r in enumerate(ref):
            matrix[i, j] = cosine(table.get(p), table.get(r))
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    return float(matrix[rows, cols].sum()), n


def score(prediction: str, reference: str, table=None, backend: str = "minilm") -> float:
    pred, ref = components(prediction), components(reference)
    if table is None:
        phrases = [v for side in (pred, ref) for values in side.values() for v in values]
        table = get_encoder(backend).lookup(phrases) if phrases else {}
    total, count = 0.0, 0
    for kind in TAGS.values():
        matched, padded = _assign(pred[kind], ref[kind], table)
        total += matched
        count += padded
    return 1.0 if count == 0 else total / count


def score_batch(predictions: Sequence[str], references: Sequence[str],
                backend: str = "minilm") -> List[float]:
    phrases = []
    for caption in list(predictions) + list(references):
        for values in components(caption).values():
            phrases.extend(values)
    table = get_encoder(backend).lookup(phrases) if phrases else {}
    return [score(p, r, table=table) for p, r in zip(predictions, references)]


def score_binary(prediction: str, reference: str) -> float:
    pred, ref = components(prediction), components(reference)
    total, count = 0.0, 0
    for kind in TAGS.values():
        p, r = set(pred[kind]), set(ref[kind])
        n = max(len(p), len(r))
        if n:
            total += len(p & r)
            count += n
    return 1.0 if count == 0 else total / count


def component_similarities(prediction: str, reference: str, table=None,
                           backend: str = "minilm") -> Dict[tuple, float]:
    pred, ref = components(prediction), components(reference)
    if table is None:
        phrases = [v for side in (pred, ref) for values in side.values() for v in values]
        table = get_encoder(backend).lookup(phrases) if phrases else {}
    out: Dict[tuple, float] = {}
    for kind in TAGS.values():
        p, r = pred[kind], ref[kind]
        if not p:
            continue
        if not r:
            out.update({(kind, v): 0.0 for v in p})
            continue
        matrix = np.zeros((len(p), len(r)), dtype=np.float32)
        for i, a in enumerate(p):
            for j, b in enumerate(r):
                matrix[i, j] = cosine(table.get(a), table.get(b))
        rows, cols = linear_sum_assignment(matrix, maximize=True)
        assigned = {i: float(matrix[i, j]) for i, j in zip(rows, cols)}
        for i, v in enumerate(p):
            out[(kind, v)] = assigned.get(i, 0.0)
    return out


def _matched(pred: Sequence[str], ref: Sequence[str], table) -> tuple:
    if not pred or not ref:
        return 0.0, len(pred), len(ref)
    matrix = np.zeros((len(pred), len(ref)), dtype=np.float32)
    for i, p in enumerate(pred):
        for j, r in enumerate(ref):
            matrix[i, j] = cosine(table.get(p), table.get(r))
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    return float(matrix[rows, cols].sum()), len(pred), len(ref)


def precision_recall_f1(prediction: str, reference: str, table=None,
                        backend: str = "minilm") -> Dict[str, float]:
    pred, ref = components(prediction), components(reference)
    if table is None:
        phrases = [v for side in (pred, ref) for values in side.values() for v in values]
        table = get_encoder(backend).lookup(phrases) if phrases else {}
    total, n_pred, n_ref = 0.0, 0, 0
    for kind in TAGS.values():
        matched, tagged, reference_count = _matched(pred[kind], ref[kind], table)
        total += matched
        n_pred += tagged
        n_ref += reference_count
    precision = 1.0 if n_pred == 0 else total / n_pred
    recall = 1.0 if n_ref == 0 else total / n_ref
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1,
            "tagged": n_pred, "reference": n_ref}


def f1_batch(predictions: Sequence[str], references: Sequence[str],
             backend: str = "minilm") -> List[Dict[str, float]]:
    phrases = []
    for caption in list(predictions) + list(references):
        for values in components(caption).values():
            phrases.extend(values)
    table = get_encoder(backend).lookup(phrases) if phrases else {}
    return [precision_recall_f1(p, r, table=table)
            for p, r in zip(predictions, references)]
