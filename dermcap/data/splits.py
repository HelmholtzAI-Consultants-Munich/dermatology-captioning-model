from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Sequence


def split_pool(ids: Sequence[str], fractions=(0.8, 0.15, 0.05), seed: int = 0,
               names=("train", "val", "test")) -> Dict[str, List[str]]:
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to one")
    order = list(ids)
    random.Random(seed).shuffle(order)
    cuts, start = {}, 0
    for name, fraction in zip(names[:-1], fractions[:-1]):
        stop = start + int(round(fraction * len(order)))
        cuts[name] = order[start:stop]
        start = stop
    cuts[names[-1]] = order[start:]
    return cuts


def append_out_of_domain(partitions: Dict[str, List[str]], ids: Sequence[str],
                         counts=(700, 200, 100), names=("train", "val", "test")):
    pool, start = list(ids), 0
    for name, count in zip(names, counts):
        partitions[name] = list(partitions[name]) + pool[start:start + count]
        start += count
    return partitions


def pair_negative_captions(ids: Sequence[str], captions: Sequence[str]) -> Dict[str, str]:
    return {key: captions[i % len(captions)] for i, key in enumerate(ids)}


def stratified_candidates(by_tone: Dict[int, Sequence[str]], per_tone: int,
                          seed: int = 0, tones: Sequence[int] = None) -> Dict[int, List[str]]:
    rng = random.Random(seed)
    out: Dict[int, List[str]] = {}
    for tone in sorted(tones or by_tone):
        pool = list(by_tone.get(tone, []))
        if len(pool) < per_tone:
            continue
        rng.shuffle(pool)
        out[tone] = pool[:per_tone]
    return out


def stratified_split(selected: Dict[int, Sequence[str]], per_tone: Dict[str, int],
                     names=("fine_tune", "selection")) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {name: [] for name in names}
    for tone, ids in sorted(selected.items()):
        start = 0
        for name in names:
            take = per_tone[name]
            out[name].extend(list(ids)[start:start + take])
            start += take
    return out


def group_by_tone(records: Sequence[dict], key: str = "monk_skin_tone") -> Dict[int, List[str]]:
    out = defaultdict(list)
    for record in records:
        tone = record.get(key)
        if tone is not None:
            out[int(tone)].append(record["id"])
    return dict(out)
