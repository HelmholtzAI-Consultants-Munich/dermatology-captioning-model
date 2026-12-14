from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from ..prompts import SKIN_TONE_INSTRUCTION
from .synthetic import _client, encode_image

SCALE_MIN = 1
SCALE_MAX = 10


def estimate_tone(path: Path | str, model: str, temperature: float = 0.3,
                  client=None) -> Optional[Dict[str, object]]:
    client = client or _client()
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": SKIN_TONE_INSTRUCTION},
            {"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{encode_image(path)}"}},
            ]},
        ],
    )
    return parse_tone(response.choices[0].message.content)


def parse_tone(payload: str) -> Optional[Dict[str, object]]:
    text = (payload or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        parsed = json.loads(text.strip())
    except ValueError:
        return None
    try:
        scale = int(parsed["scale"])
    except (KeyError, TypeError, ValueError):
        return None
    if not SCALE_MIN <= scale <= SCALE_MAX:
        return None
    return {"scale": scale, "valid": bool(parsed.get("valid_scale", False))}


def label_many(images: Dict[str, Path], model: str, out_path: Path,
               temperature: float = 0.3) -> Path:
    out_path = Path(out_path)
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    client = _client()
    with out_path.open("a", encoding="utf-8") as handle:
        for key, path in images.items():
            if key in done:
                continue
            result = estimate_tone(path, model, temperature, client=client)
            record = {"id": key, "scale": None, "valid": False}
            if result is not None:
                record.update(result)
            handle.write(json.dumps(record) + "\n")
            handle.flush()
    return out_path


def valid_tones(path: Path | str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("valid") and record.get("scale") is not None:
            out[record["id"]] = int(record["scale"])
    return out
