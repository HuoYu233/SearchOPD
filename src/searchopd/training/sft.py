"""Stage 1: Multi-turn search cold-start LoRA SFT with completion-only `logits_to_keep` loss."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainingArguments, set_seed

from searchopd.config import load_yaml
from searchopd.data.dataset import load_sft_dataset
from searchopd.models.qwen import load_causal_lm, load_shared_tokenizer


def completion_only_loss(model: Any, inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, Any]:
    """Compute cross-entropy only at supervised assistant token positions via `logits_to_keep`.

    Avoids projecting the 152K-vocab `lm_head` over prompt and retrieved BM25 observation tokens,
    cutting peak logits memory by ~10x while remaining exact w.r.t. full-sequence cross-entropy.
    """
    labels = inputs["labels"]
    positions = torch.nonzero((labels[:, 1:] != -100).any(dim=0), as_tuple=False).flatten()
    if positions.numel() == 0:
        raise ValueError("Batch contains no supervised assistant tokens.")
    model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
    outputs = model(**model_inputs, logits_to_keep=positions, use_cache=False)
    expected = labels[:, positions + 1]
    loss = F.cross_entropy(
        outputs.logits.float().reshape(-1, outputs.logits.shape[-1]),
        expected.reshape(-1),
        ignore_index=-100,
    )
    return loss, outputs


class SearchSFTTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, outputs = completion_only_loss(model, inputs)
        return (loss, outputs) if return_outputs else loss


def run_sft(cfg: dict[str, Any]) -> Path:
    model_cfg, data_cfg, lora_cfg, train_cfg = cfg["model"], cfg["data"], cfg["lora"], cfg["train"]
    output_dir = Path(train_cfg["output_dir"])
    seed = int(train_cfg.get("seed", 42))
    pad_multiple = int(train_cfg.get("pad_multiple", 512))
    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 8))
    epochs = int(train_cfg.get("epochs", 1))

    tokenizer = load_shared_tokenizer(model_cfg["student_path"], model_cfg.get("teacher_path"))
    dataset = load_sft_dataset(
        data_cfg["train_file"],
        tokenizer,
        prompt_search_limit=data_cfg.get("prompt_search_limit", 3),
    )
    supervised = sum(sum(tok != -100 for tok in row["labels"]) for row in dataset)
    print(f"Loaded {len(dataset)} cold-start search dialogues ({supervised:,} assistant tokens).", flush=True)

    set_seed(seed)
    base = load_causal_lm(
        model_cfg["student_path"],
        attn_implementation=str(model_cfg.get("attn_implementation", "sdpa")),
    )
    model = get_peft_model(
        base,
        LoraConfig(
            r=int(lora_cfg.get("r", 16)),
            lora_alpha=int(lora_cfg.get("alpha", 32)),
            lora_dropout=float(lora_cfg.get("dropout", 0.05)),
            target_modules=lora_cfg.get("target_modules", "all-linear"),
            task_type="CAUSAL_LM",
            bias="none",
        ),
    )
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    def collate_single(rows: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        (row,) = rows
        length = len(row["input_ids"])
        pad = (-length) % pad_multiple
        return {
            "input_ids": torch.tensor([row["input_ids"] + [tokenizer.pad_token_id] * pad], dtype=torch.long),
            "attention_mask": torch.tensor([[1] * length + [0] * pad], dtype=torch.long),
            "labels": torch.tensor([row["labels"] + [-100] * pad], dtype=torch.long),
        }

    total_steps = math.ceil(len(dataset) * epochs / grad_accum)
    trainer = SearchSFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        data_collator=collate_single,
        args=TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=epochs,
            bf16=True,
            per_device_train_batch_size=int(train_cfg.get("micro_batch_size", 1)),
            gradient_accumulation_steps=grad_accum,
            learning_rate=float(train_cfg.get("learning_rate", 1e-4)),
            lr_scheduler_type="cosine",
            warmup_steps=math.ceil(total_steps * float(train_cfg.get("warmup_ratio", 0.03))),
            seed=seed,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            save_strategy="steps",
            save_steps=int(train_cfg.get("save_steps", 25)),
            save_total_limit=3,
            logging_steps=5,
            remove_unused_columns=False,
            report_to=[],
            optim="adamw_torch",
        ),
    )
    trainer.model_accepts_loss_kwargs = False
    trainer.train()

    adapter_dir = output_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    return adapter_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/sft.yaml"))
    run_sft(load_yaml(parser.parse_args().config))


if __name__ == "__main__":
    main()
