"""Stage 2D: Proximal Policy Optimization (PPO) with separate LoRA Critic and token-level GAE."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from searchopd.config import load_yaml
from searchopd.env.rollout import rollout_batch
from searchopd.models.qwen import CriticModel
from searchopd.rewards.search_reward import RewardConfig, score_trajectory
from searchopd.training.common import (
    pack_assistant_turns,
    policy_gradient_step,
    run_with_oom_backoff,
    save_adapter,
    setup_online_run,
)


def compute_token_gae(
    values: list[float],
    terminal_reward: float,
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> list[float]:
    """Token-level GAE over assistant action tokens (skipping BM25 tool observations).

    The scalar trajectory reward is placed at the final assistant token; intermediate tokens
    receive `r_t = 0` and bootstrap from the critic's next-token value `V(s_{t+1})`.
    """
    advantages, running, next_value = [], 0.0, 0.0
    for idx in range(len(values) - 1, -1, -1):
        step_reward = terminal_reward if idx == len(values) - 1 else 0.0
        delta = step_reward + gamma * next_value - values[idx]
        running = delta + gamma * gae_lambda * running
        advantages.append(running)
        next_value = values[idx]
    advantages.reverse()
    return advantages


def ppo_update_step(
    actor: Any,
    critic: CriticModel,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    actor_params: list[torch.nn.Parameter],
    critic_params: list[torch.nn.Parameter],
    rows: list[dict[str, Any]],
    pad_id: int,
    score_batch_size: int,
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    clip_epsilon: float = 0.2,
    value_clip: float = 0.2,
    update_passes: int = 2,
    max_grad_norm: float = 1.0,
) -> dict[str, Any]:
    """Run clipped actor + clipped value-head PPO updates over a batch of trajectories."""
    entries: list[tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for row in rows:
            turns = row["turns"]
            sizes = [len(t["sampled_token_ids"]) for t in turns]
            old_v = torch.cat(
                [critic.predict_values(*pack_assistant_turns([t], pad_id, critic.device)[:2]).cpu() for t in turns]
            )
            reward = float(row["reward"] if "reward" in row else int(row["exact_match"]))
            adv = torch.tensor(compute_token_gae(old_v.tolist(), reward, gamma=gamma, gae_lambda=gae_lambda))
            ret = old_v + adv
            entries.extend(zip(turns, adv.split(sizes), old_v.split(sizes), ret.split(sizes), strict=True))

    entries.sort(key=lambda item: len(item[0]["prefix_token_ids"]) + len(item[0]["sampled_token_ids"]))
    all_adv = torch.cat([item[1] for item in entries])
    adv_mean, adv_std = all_adv.mean(), all_adv.std(unbiased=False) + 1e-8
    n_tokens = int(all_adv.numel())
    weighted_turns = [(turn, (adv - adv_mean) / adv_std, 1.0 / n_tokens) for turn, adv, _, _ in entries]

    old_logps: list[torch.Tensor] | None = None
    policy_losses, value_losses = [], []
    for _ in range(update_passes):
        actor_opt.zero_grad(set_to_none=True)
        (p_loss, _, snapshot), score_batch_size = run_with_oom_backoff(
            lambda bs: policy_gradient_step(
                actor, weighted_turns, old_logps, pad_id, bs, clip_low=clip_epsilon, clip_high=clip_epsilon
            ),
            score_batch_size,
            actor_opt,
        )
        if old_logps is None:
            old_logps = snapshot
        torch.nn.utils.clip_grad_norm_(actor_params, max_grad_norm, error_if_nonfinite=True)
        actor_opt.step()

        critic_opt.zero_grad(set_to_none=True)
        v_loss_total = 0.0
        for turn, _, old_v, ret_v in entries:
            inputs, active, _ = pack_assistant_turns([turn], pad_id, critic.device)
            pred = critic.predict_values(inputs, active)
            old_dev, ret_dev = old_v.to(pred), ret_v.to(pred)
            clipped_v = old_dev + (pred - old_dev).clamp(-value_clip, value_clip)
            v_loss = 0.5 * torch.maximum((pred - ret_dev).square(), (clipped_v - ret_dev).square()).sum() / n_tokens
            v_loss.backward()
            v_loss_total += v_loss.detach().item()
        torch.nn.utils.clip_grad_norm_(critic_params, max_grad_norm, error_if_nonfinite=True)
        critic_opt.step()

        policy_losses.append(round(p_loss, 4))
        value_losses.append(round(v_loss_total, 4))

    return {"policy_losses": policy_losses, "value_losses": value_losses, "score_batch_size": score_batch_size}


def run_ppo(cfg: dict[str, Any]) -> Path:
    model_cfg, rollout_cfg, train_cfg = cfg["model"], cfg["rollout"], cfg["train"]
    reward_cfg = RewardConfig.from_dict(cfg.get("reward"))
    run_dir = Path(train_cfg["output_dir"])
    q_per_step = int(train_cfg.get("questions_per_step", 8))
    ckpt_interval = int(train_cfg.get("checkpoint_interval", 16))
    seed = int(train_cfg.get("seed", 42))

    ctx = setup_online_run(cfg, lr=float(train_cfg.get("actor_learning_rate", 1e-5)))
    critic = CriticModel(
        model_cfg["student_path"],
        model_cfg["sft_adapter_path"],
        attn_implementation=str(model_cfg.get("attn_implementation", "sdpa")),
    )
    critic_params = critic.trainable_parameters()
    critic_opt = torch.optim.AdamW(critic_params, lr=float(train_cfg.get("critic_learning_rate", 3e-5)))

    cases = ctx["cases"]
    total_steps = math.ceil(len(cases) / q_per_step)
    score_bs = int(train_cfg.get("score_batch_size", 1))

    for step in range(1, total_steps + 1):
        torch.manual_seed(seed + step)
        batch = cases[(step - 1) * q_per_step : step * q_per_step]
        rows = rollout_batch(
            batch,
            ctx["generator"],
            ctx["retriever"],
            max_searches=int(rollout_cfg.get("max_searches", 3)),
            remind_at_limit=True,
        )
        for row in rows:
            row.update(score_trajectory(row, reward_cfg))

        log = ppo_update_step(
            ctx["actor"],
            critic,
            ctx["optimizer"],
            critic_opt,
            ctx["params"],
            critic_params,
            rows,
            ctx["tokenizer"].pad_token_id,
            score_bs,
            gamma=float(train_cfg.get("gamma", 1.0)),
            gae_lambda=float(train_cfg.get("gae_lambda", 0.95)),
            clip_epsilon=float(train_cfg.get("clip_epsilon", 0.2)),
            value_clip=float(train_cfg.get("value_clip", 0.2)),
            update_passes=int(train_cfg.get("update_passes", 2)),
            max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
        )
        score_bs = int(log["score_batch_size"])
        log.update(step=step, steps=total_steps, em=sum(r["exact_match"] for r in rows))
        print(json.dumps(log), flush=True)
        if step % ckpt_interval == 0:
            save_adapter(run_dir, ctx["actor"], name=f"checkpoint-{step:04d}", extra_save_fn=lambda d: critic.save(d, critic_opt))

    return save_adapter(run_dir, ctx["actor"], name="adapter", extra_save_fn=lambda d: critic.save(d, critic_opt))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ppo.yaml"))
    run_ppo(load_yaml(parser.parse_args().config))


if __name__ == "__main__":
    main()
