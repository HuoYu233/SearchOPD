"""Shared assistant-token scoring, clipped policy gradient, OOM backoff, and online setup."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import torch

from searchopd.data.dataset import load_qa_cases
from searchopd.env.rollout import build_hf_generator
from searchopd.models.qwen import load_peft_adapter, load_shared_tokenizer
from searchopd.retrieval.client import BM25Client


def count_assistant_tokens(row: dict[str, Any]) -> int:
    return sum(len(turn["sampled_token_ids"]) for turn in row["turns"])


def pack_assistant_turns(
    turns: list[dict[str, Any]],
    pad_id: int,
    device: torch.device | str,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Left-pad assistant turns so the trailing `keep` positions align with generated tokens.

    For each turn `(prefix, sampled)`, input is `prefix + sampled[:-1]`: the last prefix token
    predicts `sampled[0]` and `sampled[t-1]` predicts `sampled[t]`. System prompts, questions,
    and BM25 tool observations stay in the prefix for attention context but receive zero loss.
    """
    lengths, seqs, targets_flat = [], [], []
    for turn in turns:
        prefix, sampled = turn["prefix_token_ids"], turn["sampled_token_ids"]
        if not prefix or not sampled:
            raise ValueError("Assistant turn must have non-empty prefix and sampled token IDs.")
        lengths.append(len(sampled))
        seqs.append(prefix + sampled[:-1])
        targets_flat.extend(sampled)

    width = max(len(seq) for seq in seqs)
    pads = [width - len(seq) for seq in seqs]
    input_ids = torch.tensor([[pad_id] * n + s for n, s in zip(pads, seqs, strict=True)], dtype=torch.long, device=device)
    mask = torch.tensor([[0] * n + [1] * (width - n) for n in pads], dtype=torch.long, device=device)
    positions = (mask.cumsum(dim=-1) - 1).clamp_min(0)

    keep = max(lengths)
    active = torch.arange(keep, device=device)[None, :] >= (keep - torch.tensor(lengths, device=device)[:, None])
    targets = torch.tensor(targets_flat, dtype=torch.long, device=device)
    return {"input_ids": input_ids, "attention_mask": mask, "position_ids": positions}, active, targets


def assistant_logprobs(
    model: Any,
    inputs: dict[str, torch.Tensor],
    active: torch.Tensor,
    *,
    suppress_token_id: int | None = None,
) -> torch.Tensor:
    """Compute float32 log-probabilities strictly at active assistant token positions."""
    logits = model(**inputs, use_cache=False, logits_to_keep=int(active.shape[1])).logits
    selected = logits[active].float()
    if suppress_token_id is not None:
        selected[:, suppress_token_id] = float("-inf")
    return selected.log_softmax(dim=-1)


def policy_gradient_step(
    actor: Any,
    weighted_turns: list[tuple[dict[str, Any], float | torch.Tensor, float]],
    old_logps: list[torch.Tensor] | None,
    pad_id: int,
    score_batch_size: int,
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
) -> tuple[float, int, list[torch.Tensor]]:
    """Accumulate clipped PPO/GRPO/DAPO surrogate policy loss over assistant tokens."""
    loss_total, clipped_count = 0.0, 0
    snapshot: list[torch.Tensor] = []

    for start in range(0, len(weighted_turns), score_batch_size):
        batch = weighted_turns[start : start + score_batch_size]
        turns, adv_items, weight_items = zip(*batch, strict=True)
        inputs, active, targets = pack_assistant_turns(list(turns), pad_id, actor.device)
        logps = assistant_logprobs(actor, inputs, active, suppress_token_id=pad_id)
        selected = logps.gather(-1, targets[:, None]).flatten()

        lengths = [len(turn["sampled_token_ids"]) for turn in turns]
        advantages = torch.cat(
            [
                adv.to(selected) if isinstance(adv, torch.Tensor) else selected.new_full((n,), float(adv))
                for adv, n in zip(adv_items, lengths, strict=True)
            ]
        )
        weights = selected.new_tensor([float(w) for w, n in zip(weight_items, lengths, strict=True) for _ in range(n)])

        if old_logps is None:
            old = selected.detach()
            snapshot.extend(old.cpu().split(lengths))
        else:
            old = torch.cat(old_logps[start : start + len(batch)]).to(actor.device)

        ratio = (selected - old).exp()
        clipped_ratio = ratio.clamp(1.0 - clip_low, 1.0 + clip_high)
        loss = -(torch.minimum(ratio * advantages, clipped_ratio * advantages) * weights).sum()
        loss_scalar = loss.detach().item()
        if not math.isfinite(loss_scalar):
            raise RuntimeError(f"Non-finite policy gradient loss: {loss_scalar}")
        loss.backward()

        loss_total += loss_scalar
        clipped_count += int((ratio.detach() != clipped_ratio.detach()).sum().item())

    return loss_total, clipped_count, snapshot


def run_with_oom_backoff(
    fn: Callable[[int], Any],
    score_batch_size: int,
    optimizer: torch.optim.Optimizer,
) -> tuple[Any, int]:
    """Retry backward pass with `score_batch_size=1` if a multi-turn microbatch hits CUDA OOM."""
    try:
        return fn(score_batch_size), score_batch_size
    except torch.OutOfMemoryError:
        if score_batch_size == 1:
            raise
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        return fn(1), 1


def setup_online_run(cfg: dict[str, Any], *, lr: float) -> dict[str, Any]:
    """Shared bootstrap for OPD, GRPO, DAPO, and PPO: tokenizer, QA cases, BM25, actor, optimizer."""
    model_cfg, data_cfg, rollout_cfg = cfg["model"], cfg["data"], cfg["rollout"]
    tokenizer = load_shared_tokenizer(model_cfg["student_path"], model_cfg.get("teacher_path"))
    cases = load_qa_cases(
        data_cfg["train_file"],
        sources=tuple(data_cfg.get("sources", ("nq", "hotpotqa"))),
        prompt_search_limit=rollout_cfg.get("prompt_search_limit", 3),
    )
    retriever = BM25Client(rollout_cfg["retriever_url"], topk=int(rollout_cfg.get("topk", 3)))
    actor = load_peft_adapter(
        model_cfg["student_path"],
        model_cfg["sft_adapter_path"],
        is_trainable=True,
        attn_implementation=str(model_cfg.get("attn_implementation", "sdpa")),
    )
    params = [p for p in actor.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    generator = build_hf_generator(
        actor,
        tokenizer,
        max_new_tokens=int(rollout_cfg.get("max_new_tokens", 256)),
        do_sample=True,
        temperature=float(rollout_cfg.get("temperature", 1.0)),
        record_token_ids=True,
    )
    return {
        "tokenizer": tokenizer,
        "cases": cases,
        "retriever": retriever,
        "actor": actor,
        "params": params,
        "optimizer": optimizer,
        "generator": generator,
    }


def save_adapter(
    run_dir: Path,
    model: Any,
    *,
    name: str = "adapter",
    extra_save_fn: Callable[[Path], None] | None = None,
) -> Path:
    target = run_dir / name
    target.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(target)
    if extra_save_fn is not None:
        extra_save_fn(target)
    return target
