from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Sequence

BACKENDS: Dict[str, Dict[str, str]] = {
    "minilm": {"id": "sentence-transformers/all-MiniLM-L6-v2", "pooling": "sentence-transformers"},
    "mpnet": {"id": "sentence-transformers/all-mpnet-base-v2", "pooling": "sentence-transformers"},
    "sapbert": {"id": "cambridgeltl/SapBERT-from-PubMedBERT-fulltext", "pooling": "cls"},
    "biomedbert": {"id": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
                   "pooling": "mean"},
}

#: Longest phrase, in tokens, that a component is expected to need.
MAX_TOKENS = 32


class Encoder:

    def __init__(self, backend: str = "minilm"):
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}; choose from {sorted(BACKENDS)}")
        self.name = backend
        self.spec = BACKENDS[backend]
        self._model = None
        self._tokeniser = None

    def _load(self):
        if self._model is not None:
            return
        if self.spec["pooling"] == "sentence-transformers":
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.spec["id"])
        else:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self._tokeniser = AutoTokenizer.from_pretrained(self.spec["id"])
            self._model = AutoModel.from_pretrained(self.spec["id"]).eval()
            self._torch = torch

    def encode(self, phrases: Sequence[str]):
        self._load()
        phrases = list(phrases)
        if self.spec["pooling"] == "sentence-transformers":
            return self._model.encode(phrases, convert_to_tensor=True)

        torch = self._torch
        batch = self._tokeniser(phrases, return_tensors="pt", padding=True,
                                truncation=True, max_length=MAX_TOKENS)
        with torch.no_grad():
            states = self._model(**batch).last_hidden_state
        if self.spec["pooling"] == "cls":
            return states[:, 0, :]
        mask = batch["attention_mask"].unsqueeze(-1).float()
        return (states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

    def lookup(self, phrases: Sequence[str], chunk: int = 256) -> Dict[str, object]:
        unique = sorted({p for p in phrases if p})
        table: Dict[str, object] = {}
        for start in range(0, len(unique), chunk):
            part = unique[start:start + chunk]
            for phrase, vector in zip(part, self.encode(part)):
                table[phrase] = vector
        return table


@lru_cache(maxsize=4)
def get_encoder(backend: str = "minilm") -> Encoder:
    return Encoder(backend)


def cosine(a, b) -> float:
    if a is None or b is None:
        return 0.0
    import torch

    value = torch.nn.functional.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item()
    return min(max(value, 0.0), 1.0)
