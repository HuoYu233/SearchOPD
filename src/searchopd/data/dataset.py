"""Dataset loaders: 3-rule cold-start filter (1,902 demos), completion-only SFT, and QA cases."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from searchopd.env.protocol import BOX_START_RE, DEFAULT_SYSTEM_PROMPT, TOOL_CALL_RE, with_search_policy


def is_valid_cold_start_dialogue(messages: list[dict[str, Any]]) -> bool:
    """Filter cold-start search demonstrations with 3 structural checks (2,000 -> 1,902 valid):

    1. Role alternation is `system -> user -> (assistant -> tool)* -> assistant`.
    2. Final assistant turn contains a `\\boxed{...}` answer.
    3. Total `<tool_call>...</tool_call>` blocks across assistant turns equals tool response count.
    """
    if len(messages) < 3 or len(messages) % 2 == 0:
        return False
    roles = [msg["role"] for msg in messages]
    expected = ["system", "user"] + ["assistant", "tool"] * ((len(roles) - 3) // 2) + ["assistant"]
    if roles != expected or BOX_START_RE.search(messages[-1]["content"]) is None:
        return False
    n_calls = sum(len(TOOL_CALL_RE.findall(msg["content"])) for msg in messages if msg["role"] == "assistant")
    n_tools = sum(1 for msg in messages if msg["role"] == "tool")
    return n_calls == n_tools


def encode_sft_example(tokenizer: Any, messages: list[dict[str, Any]]) -> dict[str, list[int]]:
    """Tokenize a multi-turn search dialogue and supervise assistant tokens + EOS only.

    System prompts, user questions, retrieved `<tool_response>` passages, and template delimiters
    are masked with `-100` so SFT only supervises query formulation and final answer generation.
    """

    def render(history: list[dict[str, Any]], *, generating: bool = False) -> str:
        return tokenizer.apply_chat_template(
            history, tokenize=False, add_generation_prompt=generating, enable_thinking=False
        )

    rendered = render(messages)
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]

    def char_to_token(char_offset: int) -> int:
        idx = next((i for i, (start, _) in enumerate(offsets) if start >= char_offset), None)
        if idx is None or offsets[idx][0] != char_offset or (idx > 0 and offsets[idx - 1][1] != char_offset):
            raise ValueError(f"Token boundary misaligned with assistant span at char {char_offset}.")
        return idx

    input_ids = list(encoded["input_ids"])
    labels = [-100] * len(input_ids)
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prompt_prefix = render(messages[:i], generating=True)
        finished_prefix = render(messages[: i + 1], generating=False)
        start = char_to_token(len(prompt_prefix))
        # Include assistant EOS (`<|im_end|>`) and leave the trailing template newline masked.
        stop = char_to_token(len(finished_prefix[:-1] if finished_prefix.endswith("\n") else finished_prefix))
        if stop <= start or input_ids[stop - 1] != tokenizer.eos_token_id:
            raise ValueError(f"Missing assistant text or EOS token at turn {i}.")
        labels[start:stop] = input_ids[start:stop]

    return {"input_ids": input_ids, "labels": labels}


def load_sft_dataset(
    parquet_path: str | Path,
    tokenizer: Any,
    *,
    prompt_search_limit: int | None = 3,
) -> list[dict[str, list[int]]]:
    """Load structurally valid cold-start dialogues and encode them for completion-only SFT."""
    records = pq.read_table(Path(parquet_path), columns=["messages"]).to_pylist()
    dataset: list[dict[str, list[int]]] = []
    for row in records:
        messages = row["messages"]
        if not is_valid_cold_start_dialogue(messages):
            continue
        if prompt_search_limit is not None:
            messages = with_search_policy(messages, prompt_search_limit)
        dataset.append(encode_sft_example(tokenizer, messages))
    return dataset


def load_qa_cases(
    parquet_path: str | Path,
    *,
    sources: tuple[str, ...] = ("nq", "hotpotqa"),
    prompt_search_limit: int | None = None,
    limit_per_source: int | None = None,
    question_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Load online-training or held-out QA questions into rollout case dicts."""
    rows = pq.read_table(
        Path(parquet_path),
        columns=["id", "data_source", "prompt", "golden_answers", "metadata"],
    ).to_pylist()

    if question_ids is not None:
        by_id = {f"{r['data_source']}:{r['id']}": r for r in rows}
        selected = [by_id[qid] for qid in question_ids]
    else:
        counts = {src: 0 for src in sources}
        selected = []
        for row in rows:
            src = row["data_source"]
            if src not in counts:
                continue
            if limit_per_source is not None and counts[src] >= limit_per_source:
                continue
            selected.append(row)
            counts[src] += 1

    cases: list[dict[str, Any]] = []
    for row in selected:
        facts = (row.get("metadata") or {}).get("supporting_facts") or {}
        messages = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, *row["prompt"]]
        if prompt_search_limit is not None:
            messages = with_search_policy(messages, prompt_search_limit)
        cases.append(
            {
                "id": f"{row['data_source']}:{row['id']}",
                "data_source": row["data_source"],
                "messages": messages,
                "golden_answers": list(row["golden_answers"]),
                "supporting_titles": list(dict.fromkeys(facts.get("title") or [])),
            }
        )
    return cases
