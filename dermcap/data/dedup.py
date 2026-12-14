from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.fftpack import dct

SIZE = 32
BLOCK = 8
THRESHOLD = 5

def perceptual_hash(path: Path | str) -> int:
    image = Image.open(path).convert("L").resize((SIZE, SIZE), Image.LANCZOS)
    pixels = np.asarray(image, dtype=float)
    coefficients = dct(dct(pixels, axis=0, norm="ortho"), axis=1, norm="ortho")
    low = coefficients[:BLOCK, :BLOCK].flatten()[1:]
    bits = low > np.median(low)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value

def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")

def _buckets(hashes: Dict[str, int], parts: int = 4) -> Dict[tuple, List[str]]:
    width = 63 // parts + 1
    table: Dict[tuple, List[str]] = defaultdict(list)
    for key, value in hashes.items():
        for part in range(parts):
            table[(part, (value >> (part * width)) & ((1 << width) - 1))].append(key)
    return table

def find_duplicates(hashes: Dict[str, int], threshold: int = THRESHOLD) -> List[Tuple[str, str]]:
    seen, pairs = set(), []
    for members in _buckets(hashes, parts=threshold + 1).values():
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                key = (a, b) if a < b else (b, a)
                if key in seen:
                    continue
                seen.add(key)
                if hamming(hashes[a], hashes[b]) <= threshold:
                    pairs.append(key)
    return pairs

def groups(hashes: Dict[str, int], threshold: int = THRESHOLD) -> List[List[str]]:
    parent: Dict[str, str] = {k: k for k in hashes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in find_duplicates(hashes, threshold):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    out: Dict[str, List[str]] = defaultdict(list)
    for key in hashes:
        out[find(key)].append(key)
    return [sorted(v) for v in out.values() if len(v) > 1]

def deduplicate(partitions: Dict[str, Sequence[str]], hashes: Dict[str, int],
                threshold: int = THRESHOLD, priority: Sequence[str] = ("test", "val", "train")):
    rank = {name: i for i, name in enumerate(priority)}
    home = {}
    for name, ids in partitions.items():
        for key in ids:
            home[key] = name
    keep = {name: [] for name in partitions}
    dropped = set()
    for family in groups({k: hashes[k] for k in home if k in hashes}, threshold):
        family.sort(key=lambda k: (rank.get(home[k], len(rank)), k))
        dropped.update(family[1:])
    for name, ids in partitions.items():
        keep[name] = [k for k in ids if k not in dropped]
    return keep, sorted(dropped)
