"""Multi-turn search tool-calling protocol and batched rollout engine."""

from searchopd.env.protocol import (
    BUDGET_REMINDER,
    DEFAULT_SYSTEM_PROMPT,
    exact_match,
    extract_answer,
    normalize_answer,
    normalize_title,
    parse_query,
    with_search_policy,
)
from searchopd.env.rollout import build_hf_generator, rollout_batch

__all__ = [
    "BUDGET_REMINDER",
    "DEFAULT_SYSTEM_PROMPT",
    "build_hf_generator",
    "exact_match",
    "extract_answer",
    "normalize_answer",
    "normalize_title",
    "parse_query",
    "rollout_batch",
    "with_search_policy",
]
