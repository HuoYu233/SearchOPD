"""Stage 2C: DAPO (Dynamic Sampling, Clip-Higher, Token-Level PG, Overlong Soft Shaping)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from searchopd.config import load_yaml
from searchopd.rewards.search_reward import RewardConfig
from searchopd.training.common import count_assistant_tokens, save_adapter, setup_online_run
from searchopd.training.grpo import assign_group_advantages, grpo_update_step, sample_reward_groups


def filter_mixed_groups(groups: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    """DAPO Dynamic Sampling: discard groups whose rollouts all received the exact same reward."""
    return [group for group in groups if len({row["reward"] for row in group}) > 1]


def apply_overlong_shaping(
    groups: list[list[dict[str, Any]]],
    *,
    max_trajectory_tokens: int = 1024,
    overlong_buffer: int = 256,
    reward_epsilon: float = 1e-4,
) -> int:
    """Apply linear soft penalty over `[max_tokens - buffer, max_tokens]` before group normalization."""
    shaped = 0
    for group in groups:
        for row in group:
            slack = max_trajectory_tokens - count_assistant_tokens(row)
            penalty = min(0.0, max(-1.0, slack / overlong_buffer - 1.0))
            row["shaped_reward"] = float(row["reward"]) + penalty
            if penalty != 0.0:
                shaped += 1
    assign_group_advantages(groups, reward_key="shaped_reward", reward_epsilon=reward_epsilon)
    return shaped


def run_dapo(cfg: dict[str, Any]) -> Path:
    rollout_cfg, train_cfg = cfg["rollout"], cfg["train"]
    reward_cfg = RewardConfig.from_dict(cfg.get("reward"))
    run_dir = Path(train_cfg["output_dir"])
    rollout_groups = int(train_cfg.get("rollout_batch_groups", 4))
    target_groups = int(train_cfg.get("target_groups", 4))
    group_size = int(train_cfg.get("group_size", 4))
    ckpt_interval = int(train_cfg.get("checkpoint_interval", 16))
    seed = int(train_cfg.get("seed", 42))

    ctx = setup_online_run(cfg, lr=float(train_cfg.get("learning_rate", 1e-5)))
    cases = ctx["cases"]
    total_batches = math.ceil(len(cases) / rollout_groups)
    score_bs = int(train_cfg.get("score_batch_size", 1))
    pending: list[list[dict[str, Any]]] = []

    for step in range(1, total_batches + 1):
        torch.manual_seed(seed + step)
        batch = cases[(step - 1) * rollout_groups : step * rollout_groups]
        groups = sample_reward_groups(
            batch,
            ctx["generator"],
            ctx["retriever"],
            group_size=group_size,
            max_searches=int(rollout_cfg.get("max_searches", 3)),
            reward_cfg=reward_cfg,
        )
        mixed = filter_mixed_groups(groups)
        pending.extend(mixed)

        log: dict[str, Any] = {
            "step": step,
            "steps": total_batches,
            "mixed_groups": len(mixed),
            "pending_groups": len(pending),
        }
        if pending and (len(pending) >= target_groups or step == total_batches):
            kept = pending[:target_groups]
            pending.clear()
            shaped_cnt = apply_overlong_shaping(
                kept,
                max_trajectory_tokens=int(train_cfg.get("max_trajectory_tokens", 1024)),
                overlong_buffer=int(train_cfg.get("overlong_buffer", 256)),
                reward_epsilon=float(train_cfg.get("reward_epsilon", 1e-4)),
            )
            update = grpo_update_step(
                ctx["actor"],
                ctx["optimizer"],
                ctx["params"],
                [row for group in kept for row in group],
                ctx["tokenizer"].pad_token_id,
                score_bs,
                update_passes=int(train_cfg.get("update_passes", 2)),
                clip_low=float(train_cfg.get("clip_low", 0.2)),
                clip_high=float(train_cfg.get("clip_high", 0.28)),
                token_average=True,
                max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
            )
            score_bs = int(update["score_batch_size"])
            log.update(update, used_groups=len(kept), shaped_trajectories=shaped_cnt, pending_groups=0)
            if step % ckpt_interval == 0:
                save_adapter(run_dir, ctx["actor"], name=f"checkpoint-{step:04d}")

        print(json.dumps(log), flush=True)

    return save_adapter(run_dir, ctx["actor"], name="adapter")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dapo.yaml"))
    run_dapo(load_yaml(parser.parse_args().config))


if __name__ == "__main__":
    main()
