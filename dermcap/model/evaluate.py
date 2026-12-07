from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..metrics.concept_match import score_batch
from ..tagging import is_balanced


def load_for_inference(base_model: str, checkpoint: Optional[Path] = None,
                       merged_model: Optional[str] = None, four_bit: bool = False):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText

    quantisation = None
    if four_bit:
        from transformers import BitsAndBytesConfig

        quantisation = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)

    source = merged_model or base_model
    processor = AutoProcessor.from_pretrained(source, use_fast=True)
    model = AutoModelForImageTextToText.from_pretrained(
        source, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        device_map="auto", quantization_config=quantisation)

    if merged_model is None and checkpoint is not None:
        from .train import TrainingConfig, load_model

        model, processor = load_model(TrainingConfig(base_model=base_model))
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state.get("state_dict", state), strict=False)
        model = model.merge_and_unload()
    model.eval()
    processor.tokenizer.padding_side = "left"
    return model, processor


def generate(model, processor, dataset, batch_size: int = 4,
             max_new_tokens: int = 1000) -> List[dict]:
    import torch
    from torch.utils.data import DataLoader

    from .dataset import collate_for_generation

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collate_for_generation(processor))
    device = next(model.parameters()).device
    out, position = [], 0
    for inputs, references in loader:
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            tokens = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                    do_sample=False)
        texts = processor.tokenizer.batch_decode(
            tokens[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for text, reference in zip(texts, references):
            record = dataset.record(position)
            out.append({"id": record["id"], "prediction": text.strip(),
                        "reference": reference})
            position += 1
    return out


def evaluate(predictions: Sequence[dict], backend: str = "minilm") -> Dict:
    scores = score_batch([p["prediction"] for p in predictions],
                         [p["reference"] for p in predictions], backend=backend)
    balanced = sum(is_balanced(p["prediction"]) for p in predictions)
    return {
        "backend": backend,
        "n": len(predictions),
        "concept_match": sum(scores) / len(scores) if scores else 0.0,
        "tags_balanced": balanced,
        "per_caption": [{"id": p["id"], "concept_match": s}
                        for p, s in zip(predictions, scores)],
    }


def select_checkpoint(results: Dict[str, Dict]) -> str:
    return max(results, key=lambda name: results[name]["concept_match"])


def write(results: Dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return path
