from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from PIL import Image
from torch.utils.data import Dataset


class CaptionDataset(Dataset):

    def __init__(self, records: Sequence[dict] | Path | str, image_root: Path | str,
                 shuffle_seed: Optional[int] = None):
        if isinstance(records, (str, Path)):
            records = json.loads(Path(records).read_text(encoding="utf-8"))
        self.records: List[dict] = list(records)
        self.image_root = Path(image_root)
        self.order = list(range(len(self.records)))
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(self.order)

    def __len__(self) -> int:
        return len(self.records)

    def record(self, index: int) -> dict:
        return self.records[self.order[index]]

    def __getitem__(self, index: int):
        item = self.record(index)
        path = Path(item["image"])
        if not path.is_absolute():
            path = self.image_root / path
        return Image.open(path).convert("RGB"), item["caption"]


def collate_for_training(processor, max_length: int = 1024) -> Callable:
    import torch

    def collate(batch):
        images, captions = zip(*batch)
        texts = [c + processor.tokenizer.eos_token for c in captions]
        encoded = processor(images=list(images), text=list(texts), return_tensors="pt",
                            padding=True, truncation=True, max_length=max_length)
        labels = encoded["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        image_token = getattr(processor.tokenizer, "image_token_id", None)
        if image_token is not None:
            labels[labels == image_token] = -100
        encoded["labels"] = labels
        return encoded

    return collate


def collate_for_generation(processor) -> Callable:

    def collate(batch):
        images, captions = zip(*batch)
        encoded = processor(images=list(images), return_tensors="pt", padding=True)
        return encoded, list(captions)

    return collate
