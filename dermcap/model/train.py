from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence


@dataclass
class TrainingConfig:

    base_model: str = "google/gemma-3-12b-pt"
    train_json: Optional[Path] = None
    val_json: Optional[Path] = None
    image_root: Optional[Path] = None
    output_dir: Path = Path("checkpoints")
    init_from: Optional[Path] = None

    epochs: int = 15
    effective_batch_size: int = 32
    micro_batch_size: int = 2
    learning_rate: float = 5e-5
    max_learning_rate: float = 1e-4
    gradient_clip: float = 1.0
    checkpoints_per_epoch: int = 3

    lora_rank: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_init: str = "gaussian"

    seed: int = 0
    precision: str = "bf16-mixed"
    num_workers: int = 8

    def accumulation(self) -> int:
        return max(1, self.effective_batch_size // self.micro_batch_size)


def adapter_targets(model) -> List[str]:
    import torch

    names = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            parts = name.split(".")
            names.add(parts[-1] if len(parts) > 1 else parts[0])
    names.discard("lm_head")
    return sorted(names)


def load_model(config: TrainingConfig):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, AutoModelForImageTextToText

    processor = AutoProcessor.from_pretrained(config.base_model, use_fast=True)
    model = AutoModelForImageTextToText.from_pretrained(
        config.base_model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})
        model.resize_token_embeddings(len(tokenizer))
    tokenizer.padding_side = "right"
    model = get_peft_model(model, LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        init_lora_weights=config.lora_init,
        target_modules=adapter_targets(model),
        task_type="CAUSAL_LM",
    ))
    return model, processor


def train(config: TrainingConfig):
    import lightning as L
    import torch
    from lightning.pytorch.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader

    from .dataset import CaptionDataset, collate_for_training

    L.seed_everything(config.seed)
    model, processor = load_model(config)
    if config.init_from is not None:
        state = torch.load(config.init_from, map_location="cpu")
        model.load_state_dict(state.get("state_dict", state), strict=False)

    train_set = CaptionDataset(config.train_json, config.image_root, shuffle_seed=config.seed)
    collate = collate_for_training(processor)
    loader = DataLoader(train_set, batch_size=config.micro_batch_size, shuffle=True,
                        num_workers=config.num_workers, collate_fn=collate)

    steps = max(1, len(loader) // config.accumulation()) * config.epochs

    class Module(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.model = model

        def training_step(self, batch, _):
            loss = self.model(**batch).loss
            self.log("train_loss", loss, prog_bar=True)
            return loss

        def configure_optimizers(self):
            optimiser = torch.optim.AdamW(
                [p for p in self.model.parameters() if p.requires_grad],
                lr=config.learning_rate)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimiser, max_lr=config.max_learning_rate, total_steps=steps)
            return {"optimizer": optimiser,
                    "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    every = max(1, len(loader) // config.checkpoints_per_epoch)
    trainer = L.Trainer(
        max_epochs=config.epochs,
        accumulate_grad_batches=config.accumulation(),
        gradient_clip_val=config.gradient_clip,
        precision=config.precision,
        default_root_dir=str(config.output_dir),
        callbacks=[ModelCheckpoint(dirpath=str(config.output_dir), save_top_k=-1,
                                   every_n_train_steps=every)],
    )
    trainer.fit(Module(), loader)
    return config.output_dir
