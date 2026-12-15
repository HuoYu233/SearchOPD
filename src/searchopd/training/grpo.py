"""Stage 2B: Group Relative Policy Optimization (GRPO) with tiered format+EM reward."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import stdev
from typing import Any

import torch

from searchopd.config import load_yaml
from searchopd.env.rollout import TurnGenerator, rollout_batch
from searchopd.retrieval.client import BM25Client
from searchopd.rewards.search_reward import RewardConfig, score_trajectory
from searchopd.training.common import (
    count_assistant_tokens,
    policy_gradient_step,
    run_with_oom_backoff,
    save_adapter,
    setup_online_run,
)


def sample_reward_groups(
    cases: list[dict[str, Any]],
    generator: TurnGenerator,
    retriever: BM25Client,
    *,
    group_size: int = 4,
    max_searches: int = 3,
    reward_cfg: RewardConfig | None = None,
) -> list[list[dict[str, Any]]]:
    """Sample `group_size` live search trajectories per question and score each trajectory."""
    copies = [{**case, "id": f"{case['id']}#{s}"} for case in cases for s in range(group_size)]
    rolled = {
        row["id"]: row
        for row in rollout_batch(copies, generator, retriever, max_searches=max_searches, remind_at_limit=True)
    }
    groups: list[list[dict[str, Any]]] = []
    for case in cases:
        group = []
        for s in range(group_size):
            row = {**rolled[f"{case['id']}#{s}"], "id": case["id"], "sample": s}
            row.update(score_trajectory(row, reward_cfg))
            group.append(row)
        groups.append(group)
    return groups


def assign_group_advantages(
    groups: list[list[dict[str, Any]]],
    *,
    reward_key: str = "reward",
    reward_epsilon: float = 1e-4,
) -> None:
    """Compute within-group standardized advantages: `A_i = (r_i - mean) / (std + eps)`."""
    for group in groups:
        rewards = [float(row[reward_key]) for row in group]
        mean = sum(rewards) / len(rewards)
        scale = (stdev(rewards) if len(rewards) > 1 else 0.0) + reward_epsilon
        for row, r in zip(group, rewards, strict=True):
            row["advantage"] = (r - mean) / scale


def grpo_update_step(
    actor: Any,
    optimizer: torch.optim.Optimizer,
    parameters: list[torch.nn.Parameter],
    trajectories: list[dict[str, Any]],
    pad_id: int,
    score_batch_size: int,
    *,
    update_passes: int = 2,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    token_average: bool = False,
    max_grad_norm: float = 1.0,
) -> dict[str, Any]:
    """Run clipped group-relative policy updates over non-zero-advantage trajectories.

    - `token_average=False` (GRPO): equal weight per trajectory (`1 / (N_traj * L_traj)` per token).
    - `token_average=True` (DAPO): equal weight per generated token (`1 / total_tokens`).
    """
    weighted_turns: list[tuple[dict[str, Any], float, float]] = []
    for row in trajectories:
        if row["advantage"] == 0.0:
            continue
        weight = 1.0 / (len(trajectories) * count_assistant_tokens(row))
        weighted_turns.extend((turn, float(row["advantage"]), weight) for turn in row["turns"])

    weighted_turns.sort(key=lambda item: len(item[0]["prefix_token_ids"]) + len(item[0]["sampled_token_ids"]))
    active_tokens = sum(len(turn["sampled_token_ids"]) for turn, _, _ in weighted_turns)
    if token_average and active_tokens > 0:
        total_tokens = sum(count_assistant_tokens(row) for row in trajectories)
        weighted_turns = [(turn, adv, 1.0 / total_tokens) for turn, adv, _ in weighted_turns]

    if not weighted_turns:
        return {"optimizer_updates": 0, "score_batch_size": score_batch_size}

    old_logps: list[torch.Tensor] | None = None
    losses, clip_fracs = [], []
    for _ in range(update_passes):
        optimizer.zero_grad(set_to_none=True)
        (loss_val, clipped, snapshot), score_batch_size = run_with_oom_backoff(
            lambda bs: policy_gradient_step(
                actor, weighted_turns, old_logps, pad_id, bs, clip_low=clip_low, clip_high=clip_high
            ),
            score_batch_size,
            optimizer,
        )
        torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        if old_logps is None:
            old_logps = snapshot
        losses.append(round(loss_val, 4))
        clip_fracs.append(round(clipped / active_tokens, 4))

    return {
        "optimizer_updates": update_passes,
        "policy_losses": losses,
        "clipped_frac": clip_fracs,
        "score_batch_size": score_batch_size,
    }


def run_grpo(cfg: dict[str, Any]) -> Path:
    rollout_cfg, train_cfg = cfg["rollout"], cfg["train"]
    reward_cfg = RewardConfig.from_dict(cfg.get("reward"))
    run_dir = Path(train_cfg["output_dir"])
    q_per_step = int(train_cfg.get("questions_per_step", 4))
    group_size = int(train_cfg.get("group_size", 4))
    clip_eps = float(train_cfg.get("clip_epsilon", 0.2))
    ckpt_interval = int(train_cfg.get("checkpoint_interval", 16))
    seed = int(train_cfg.get("seed", 42))

    ctx = setup_online_run(cfg, lr=float(train_cfg.get("learning_rate", 1e-5)))
    cases = ctx["cases"]
    total_steps = math.ceil(len(cases) / q_per_step)
    score_bs = int(train_cfg.get("score_batch_size", 2))

    for step in range(1, total_steps + 1):
        torch.manual_seed(seed + step)
        batch = cases[(step - 1) * q_per_step : step * q_per_step]
        groups = sample_reward_groups(
            batch,
            ctx["generator"],
            ctx["retriever"],
            group_size=group_size,
            max_searches=int(rollout_cfg.get("max_searches", 3)),
            reward_cfg=reward_cfg,
        )
        assign_group_advantages(groups, reward_epsilon=float(train_cfg.get("reward_epsilon", 1e-4)))
        rows = [row for group in groups for row in group]

        log = grpo_update_step(
            ctx["actor"],
            ctx["optimizer"],
            ctx["params"],
            rows,
            ctx["tokenizer"].pad_token_id,
            score_bs,
            update_passes=int(train_cfg.get("update_passes", 2)),
            clip_low=clip_eps,
            clip_high=clip_eps,
            max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
        )
        score_bs = int(log["score_batch_size"])
        mixed_groups = sum(len({r["reward"] for r in g}) > 1 for g in groups)
        log.update(step=step, steps=total_steps, mixed_groups=mixed_groups, em=sum(r["exact_match"] for r in rows))
        print(json.dumps(log), flush=True)
        if step % ckpt_interval == 0:
            save_adapter(run_dir, ctx["actor"], name=f"checkpoint-{step:04d}")

    return save_adapter(run_dir, ctx["actor"], name="adapter")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/grpo.yaml"))
    run_grpo(load_yaml(parser.parse_args().config))


if __name__ == "__main__":
    main()
