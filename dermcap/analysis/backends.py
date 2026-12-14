from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

from ..metrics.agreement import component_roc, rank_agreement, rho_difference


def backend_table(reference_f1: Sequence[float], groups: Sequence,
                  scores: Mapping[str, Sequence[float]],
                  replicates: int = 5000,
                  seed: int = 20260819) -> Dict[str, List[Dict[str, object]]]:
    rows = [dict(backend=name, **rank_agreement(reference_f1, values))
            for name, values in scores.items()]
    rows.sort(key=lambda row: -row["rho"])
    pairs = []
    for position, leader in enumerate(rows):
        for trailing in rows[position + 1:]:
            difference = rho_difference(reference_f1, groups,
                                        scores[leader["backend"]],
                                        scores[trailing["backend"]],
                                        replicates=replicates, seed=seed)
            pairs.append(dict(leader=leader["backend"],
                              trailing=trailing["backend"], **difference))
    return {"backends": rows, "pairs": pairs}


__all__ = ["backend_table", "component_roc", "rank_agreement", "rho_difference"]
