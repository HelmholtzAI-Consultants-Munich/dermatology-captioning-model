from __future__ import annotations

import re
from collections import OrderedDict
from typing import Dict, List

from .vocabulary import TAGS

TAG_RE = re.compile(r"<(c|l|d)>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
OPEN_RE = re.compile(r"<(c|l|d)>", re.IGNORECASE)
CLOSE_RE = re.compile(r"</(c|l|d)>", re.IGNORECASE)


def strip_tags(caption: str) -> str:
    return re.sub(r"</?(c|l|d)>", "", caption or "", flags=re.IGNORECASE)


def iter_components(caption: str):
    for tag, text in TAG_RE.findall(caption or ""):
        yield TAGS[tag.lower()], text.strip()


def components(caption: str, unique: bool = True) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {name: [] for name in TAGS.values()}
    for kind, text in iter_components(caption):
        out[kind].append(text)
    if unique:
        for kind, values in out.items():
            out[kind] = sorted(OrderedDict.fromkeys(v.lower() for v in values))
    return out


def is_balanced(caption: str) -> bool:
    opens = [t.lower() for t in OPEN_RE.findall(caption or "")]
    closes = [t.lower() for t in CLOSE_RE.findall(caption or "")]
    return sorted(opens) == sorted(closes)


def preserves_text(tagged: str, plain: str) -> bool:
    return strip_tags(tagged).strip() == (plain or "").strip()


def normalise(caption: str) -> str:
    text = re.sub(r"</([CLD])>", lambda m: "</%s>" % m.group(1).lower(), caption or "")
    for _ in range(3):
        text = re.sub(r"<(c|l|d)>\s*<\1>(.*?)</\1>\s*</\1>", r"<\1>\2</\1>",
                      text, flags=re.DOTALL)
    return text
