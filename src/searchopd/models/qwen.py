"""Qwen3 student/teacher loading, tokenizer alignment, and separate LoRA PPO critic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_shared_tokenizer(student_path: str | Path, teacher_path: str | Path | None = None) -> Any:
    """Load student tokenizer and verify exact vocab + chat-template alignment with the teacher.

    Full-vocabulary reverse KL requires student and teacher logits to share identical token IDs,
    output vocabulary size, EOS stop token, and chat template.
    """
    student_dir = Path(student_path)
    student_tok = AutoTokenizer.from_pretrained(student_dir, local_files_only=True)

    if teacher_path is not None:
        teacher_dir = Path(teacher_path)
        teacher_tok = AutoTokenizer.from_pretrained(teacher_dir, local_files_only=True)
        if student_tok.get_vocab() != teacher_tok.get_vocab() or student_tok.eos_token_id != teacher_tok.eos_token_id:
            raise ValueError("Student and teacher vocabularies or EOS tokens do not match.")
        s_vocab = json.loads((student_dir / "config.json").read_text(encoding="utf-8"))["vocab_size"]
        t_vocab = json.loads((teacher_dir / "config.json").read_text(encoding="utf-8"))["vocab_size"]
        if s_vocab != t_vocab or not teacher_tok.chat_template:
            raise ValueError("Student/teacher output vocab_size or chat_template are incompatible.")
        student_tok.chat_template = teacher_tok.chat_template
    return student_tok


def load_causal_lm(
    model_path: str | Path,
    *,
    attn_implementation: str = "sdpa",
    dtype: torch.dtype = torch.bfloat16,
    device: str | int = 0,
) -> Any:
    """Load a Qwen3 causal LM in BF16 with strict weight-key validation."""
    model, info = AutoModelForCausalLM.from_pretrained(
        Path(model_path),
        local_files_only=True,
        dtype=dtype,
        device_map={"": device},
        attn_implementation=attn_implementation,
        output_loading_info=True,
    )
    bad = {k: v for k, v in info.items() if k in ("missing_keys", "unexpected_keys", "mismatched_keys") and v}
    if bad:
        raise RuntimeError(f"Incomplete checkpoint load from {model_path}: {bad}")
    return model


def load_peft_adapter(
    base_model_path: str | Path,
    adapter_path: str | Path,
    *,
    is_trainable: bool = True,
    attn_implementation: str = "sdpa",
    device: str | int = 0,
) -> PeftModel:
    """Load a base Qwen3 model with a LoRA adapter.

    `.eval()` keeps LoRA dropout off during online RL/OPD so rollout policy == pass-1 scoring policy.
    """
    base = load_causal_lm(base_model_path, attn_implementation=attn_implementation, device=device)
    return PeftModel.from_pretrained(base, Path(adapter_path), is_trainable=is_trainable).eval()


class CriticModel:
    """Separate LoRA critic paired with a zero-initialized scalar value head for PPO."""

    def __init__(
        self,
        base_model_path: str | Path,
        adapter_path: str | Path,
        *,
        attn_implementation: str = "sdpa",
        device: str | int = 0,
    ) -> None:
        self.backbone = load_peft_adapter(
            base_model_path, adapter_path, is_trainable=True, attn_implementation=attn_implementation, device=device
        )
        self.value_head = torch.nn.Linear(int(self.backbone.config.hidden_size), 1, device=self.backbone.device)
        torch.nn.init.zeros_(self.value_head.weight)
        torch.nn.init.zeros_(self.value_head.bias)

    @property
    def device(self) -> torch.device:
        return self.backbone.device

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [p for p in self.backbone.parameters() if p.requires_grad] + list(self.value_head.parameters())

    def predict_values(self, inputs: dict[str, torch.Tensor], active: torch.Tensor) -> torch.Tensor:
        """Predict scalar values at active assistant tokens, bypassing `lm_head` to save VRAM."""
        hidden = self.backbone.get_base_model().model(**inputs, use_cache=False).last_hidden_state
        return self.value_head(hidden[:, -active.shape[1] :][active].float()).flatten()

    def save(self, checkpoint_dir: Path, optimizer: torch.optim.Optimizer) -> None:
        self.backbone.save_pretrained(checkpoint_dir / "critic")
        torch.save(
            {"value_head": self.value_head.state_dict(), "optimizer": optimizer.state_dict()},
            checkpoint_dir / "critic_state.pt",
        )
