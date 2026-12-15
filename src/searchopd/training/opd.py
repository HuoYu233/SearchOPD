"""Stage 2A: Online On-Policy Distillation (OPD) via full-vocabulary reverse KL."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from searchopd.config import load_yaml
from searchopd.env.rollout import rollout_batch
from searchopd.models.qwen import load_causal_lm
from searchopd.training.common import (
    assistant_logprobs,
    pack_assistant_turns,
    run_with_oom_backoff,
    save_adapter,
    setup_online_run,
)


def reverse_kl_step(
    student: Any,
    teacher: Any,
    turns: list[dict[str, Any]],
    total_tokens: int,
    pad_id: int,
    score_batch_size: int,
) -> float:
    """Accumulate full-vocabulary reverse KL strictly over assistant-generated tokens.

    At every assistant token position `t` in the student's live search context `c_t`:
        KL(p_S(.|c_t) || p_T(.|c_t)) = sum_v p_S(v|c_t) * (log p_S(v|c_t) - log p_T(v|c_t))
    """
    total_kl = 0.0
    for start in range(0, len(turns), score_batch_size):
        batch = turns[start : start + score_batch_size]
        inputs, active, _ = pack_assistant_turns(batch, pad_id, student.device)
        with torch.no_grad():
            teacher_lp = assistant_logprobs(teacher, inputs, active)
        student_lp = assistant_logprobs(student, inputs, active)

        kl_sum = (student_lp.exp() * (student_lp - teacher_lp)).sum()
        kl_scalar = kl_sum.detach().item()
        if not math.isfinite(kl_scalar) or kl_scalar < -1e-3:
            raise RuntimeError(f"Invalid assistant-token reverse KL: {kl_scalar}")
        (kl_sum / total_tokens).backward()
        total_kl += kl_scalar
    return total_kl


def opd_update(
    student: Any,
    teacher: Any,
    optimizer: torch.optim.Optimizer,
    parameters: list[torch.nn.Parameter],
    trajectories: list[dict[str, Any]],
    pad_id: int,
    score_batch_size: int,
    *,
    max_grad_norm: float = 1.0,
) -> dict[str, Any]:
    """Run one on-policy distillation step over a batch of live student search trajectories."""
    turns = [turn for row in trajectories for turn in row["turns"]]
    turns.sort(key=lambda t: len(t["prefix_token_ids"]) + len(t["sampled_token_ids"]))
    n_tokens = sum(len(turn["sampled_token_ids"]) for turn in turns)
    if n_tokens == 0:
        raise RuntimeError("No assistant tokens to supervise in OPD step.")

    optimizer.zero_grad(set_to_none=True)
    total_kl, score_batch_size = run_with_oom_backoff(
        lambda bs: reverse_kl_step(student, teacher, turns, n_tokens, pad_id, bs),
        score_batch_size,
        optimizer,
    )
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True).item()
    optimizer.step()
    return {
        "assistant_tokens": n_tokens,
        "reverse_kl": round(total_kl / n_tokens, 4),
        "grad_norm": round(grad_norm, 4),
        "score_batch_size": score_batch_size,
    }


def run_opd(cfg: dict[str, Any]) -> Path:
    model_cfg, rollout_cfg, train_cfg = cfg["model"], cfg["rollout"], cfg["train"]
    run_dir = Path(train_cfg["output_dir"])
    lr = float(train_cfg.get("learning_rate", 3e-5))
    q_per_step = int(train_cfg.get("questions_per_step", 4))
    ckpt_interval = int(train_cfg.get("checkpoint_interval", 16))
    seed = int(train_cfg.get("seed", 42))

    ctx = setup_online_run(cfg, lr=lr)
    student, optimizer, params = ctx["actor"], ctx["optimizer"], ctx["params"]
    teacher = load_causal_lm(
        model_cfg["teacher_path"],
        attn_implementation=str(model_cfg.get("attn_implementation", "sdpa")),
    ).requires_grad_(False).eval()

    cases = ctx["cases"]
    total_steps = math.ceil(len(cases) / q_per_step)
    score_bs = int(train_cfg.get("score_batch_size", 2))

    for step in range(1, total_steps + 1):
        torch.manual_seed(seed + step)
        batch = cases[(step - 1) * q_per_step : step * q_per_step]
        trajectories = rollout_batch(
            batch,
            ctx["generator"],
            ctx["retriever"],
            max_searches=int(rollout_cfg.get("max_searches", 3)),
            remind_at_limit=True,
        )
        log = opd_update(
            student,
            teacher,
            optimizer,
            params,
            trajectories,
            ctx["tokenizer"].pad_token_id,
            score_bs,
            max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
        )
        score_bs = int(log["score_batch_size"])
        log.update(
            step=step,
            steps=total_steps,
            searches=sum(r["searches"] for r in trajectories),
            em=sum(r["exact_match"] for r in trajectories),
        )
        print(json.dumps(log), flush=True)
        if step % ckpt_interval == 0:
            save_adapter(run_dir, student, name=f"checkpoint-{step:04d}")

    return save_adapter(run_dir, student, name="adapter")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/opd.yaml"))
    run_opd(load_yaml(parser.parse_args().config))


if __name__ == "__main__":
    main()
