from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

from ..tagging import components
from ..vocabulary import TAGS


def _prf(kept: int, dropped: int, added: int) -> Dict[str, float]:
    precision = 0.0 if kept + dropped == 0 else kept / (kept + dropped)
    recall = 0.0 if kept + added == 0 else kept / (kept + added)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1,
            "kept": kept, "dropped": dropped, "added": added}


def _as_components(value) -> Dict[str, Sequence[str]]:
    if isinstance(value, str):
        return components(value)
    return {kind: [str(v).lower() for v in value.get(kind, [])]
            for kind in TAGS.values()}


def counts(prediction, reference) -> Dict[str, Tuple[int, int, int]]:
    pred, ref = _as_components(prediction), _as_components(reference)
    out: Dict[str, Tuple[int, int, int]] = {}
    for kind in TAGS.values():
        left, right = set(pred[kind]), set(ref[kind])
        out[kind] = (len(left & right), len(left - right), len(right - left))
    return out


def retention(pairs: Iterable[Sequence[str]]) -> Dict[str, Dict[str, float]]:
    totals = {kind: [0, 0, 0] for kind in list(TAGS.values()) + ["all"]}
    for prediction, reference in pairs:
        for kind, (kept, dropped, added) in counts(prediction, reference).items():
            for key in (kind, "all"):
                totals[key][0] += kept
                totals[key][1] += dropped
                totals[key][2] += added
    return {key: _prf(*value) for key, value in totals.items()}
