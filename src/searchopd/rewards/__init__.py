"""Tiered correctness + interaction-format reward (Search-R1 v0.3) and pure-EM ablation."""

from searchopd.rewards.search_reward import (
    RewardConfig,
    complete_search_turn,
    compute_tiered_reward,
    score_trajectory,
)

__all__ = ["RewardConfig", "complete_search_turn", "compute_tiered_reward", "score_trajectory"]
