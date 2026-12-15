"""Search-R1 v0.3 tiered correctness + interaction-format reward (and pure-EM ablation).

Reward tiers (`format_tiered`):
  - `1.0` : Exact-match answer AND strict multi-turn tool/box structure
  - `0.8` : Exact-match answer BUT non-strict structure (e.g. duplicate boxes / trailing spam)
  - `0.2` : Wrong answer BUT strict multi-turn search + single final `\\boxed{}` structure
  - `0.1` : Wrong answer, non-strict structure, but contains a parseable `\\boxed{}` answer
  - `0.0` : No parseable answer (search limit, invalid tool call, or truncated)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from searchopd.env.protocol import BOX_START_RE, TOOL_CALL_RE, closing_brace, exact_match, extract_answer


@dataclass(frozen=True)
class RewardConfig:
    mode: str = "format_tiered"  # "format_tiered" or "exact_match"
    answer_score: float = 1.0
    structure_format_score: float = 0.2
    final_format_score: float = 0.1

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> RewardConfig:
        cfg = cfg or {}
        return cls(
            mode=str(cfg.get("mode", "format_tiered")),
            answer_score=float(cfg.get("answer_score", 1.0)),
            structure_format_score=float(cfg.get("structure_format_score", 0.2)),
            final_format_score=float(cfg.get("final_format_score", 0.1)),
        )


def complete_search_turn(turn: dict[str, Any]) -> bool:
    """An intermediate search turn must execute BM25 and end in exactly one `<tool_call>`."""
    text = turn["assistant"]
    call = TOOL_CALL_RE.search(text)
    return (
        "hits" in turn
        and call is not None
        and text.count("<tool_call>") == text.count("</tool_call>") == 1
        and not text[call.end() :].strip()
        and BOX_START_RE.search(text[: call.start()]) is None
    )


def compute_tiered_reward(row: dict[str, Any], cfg: RewardConfig | None = None) -> dict[str, Any]:
    config = cfg or RewardConfig()
    turns = row["turns"]
    last_turn = turns[-1]["assistant"]

    answer = extract_answer(TOOL_CALL_RE.sub("", last_turn))
    boxes = list(BOX_START_RE.finditer(last_turn))
    box_end = closing_brace(last_turn, boxes[0].end() - 1) if len(boxes) == 1 else None
    structure_valid = (
        answer is not None
        and box_end is not None
        and not last_turn[box_end + 1 :].strip()
        and "<tool_call>" not in last_turn
        and "</tool_call>" not in last_turn
        and all(complete_search_turn(turn) for turn in turns[:-1])
    )

    if exact_match(answer, row["golden_answers"]):
        reward = config.answer_score if structure_valid else (config.answer_score - config.structure_format_score)
    elif structure_valid:
        reward = config.structure_format_score
    elif answer is not None:
        reward = config.final_format_score
    else:
        reward = 0.0

    return {"reward": float(reward), "structure_format_valid": structure_valid, "final_format_valid": answer is not None}


def score_trajectory(row: dict[str, Any], cfg: RewardConfig | None = None) -> dict[str, Any]:
    config = cfg or RewardConfig()
    tiered = compute_tiered_reward(row, config)
    if config.mode == "exact_match":
        return {**tiered, "reward": float(int(row["exact_match"]))}
    if config.mode == "format_tiered":
        return tiered
    raise ValueError(f"Unknown reward mode: {config.mode!r}")
