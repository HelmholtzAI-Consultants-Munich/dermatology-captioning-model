from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional

from ..prompts import CAPTION_INSTRUCTION, TAG_INSERTION_INSTRUCTION
from ..tagging import is_balanced, preserves_text


def _client():
    from openai import OpenAI

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("set OPENAI_API_KEY in the environment")
    return OpenAI(api_key=key)


def encode_image(path: Path | str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def caption_image(path: Path | str, model: str, temperature: float = 0.05,
                  client=None, instruction: str = CAPTION_INSTRUCTION) -> str:
    client = client or _client()
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": instruction},
            {"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{encode_image(path)}"}},
            ]},
        ],
    )
    return response.choices[0].message.content.strip()


def caption_many(images: Dict[str, Path], model: str, out_path: Path,
                 temperature: float = 0.05) -> Path:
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
            caption = caption_image(path, model, temperature, client=client)
            handle.write(json.dumps({"id": key, "caption": caption}) + "\n")
            handle.flush()
    return out_path


def insert_tags(caption: str, model: str, client=None, temperature: float = 0.0) -> Optional[str]:
    client = client or _client()
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": TAG_INSERTION_INSTRUCTION},
            {"role": "user", "content": caption},
        ],
    )
    tagged = response.choices[0].message.content.strip()
    if not is_balanced(tagged) or not preserves_text(tagged, caption):
        return None
    return tagged
