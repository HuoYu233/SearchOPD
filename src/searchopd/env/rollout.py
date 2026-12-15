"""Lockstep batched multi-turn search rollout engine and unified HuggingFace turn generator."""

from __future__ import annotations

from typing import Any, Callable

from searchopd.env.protocol import BUDGET_REMINDER, exact_match, extract_answer, normalize_title, parse_query
from searchopd.retrieval.client import BM25Client, format_observation

TurnGenerator = Callable[[list[list[dict[str, Any]]]], list[tuple[str, dict[str, Any]]]]


def build_hf_generator(
    model: Any,
    tokenizer: Any,
    *,
    max_new_tokens: int = 256,
    do_sample: bool = False,
    temperature: float = 1.0,
    record_token_ids: bool = False,
) -> TurnGenerator:
    """Build a left-padded batched generator for greedy evaluation or stochastic RL/OPD rollouts."""
    import torch
    from transformers import GenerationConfig

    tokenizer.padding_side = "left"
    pad_id, eos_id = tokenizer.pad_token_id, tokenizer.eos_token_id
    if pad_id is None or eos_id is None or pad_id == eos_id:
        raise ValueError("Batched generation requires distinct pad_token_id and eos_token_id.")

    gen_kwargs: dict[str, Any] = {
        "do_sample": do_sample,
        "max_new_tokens": max_new_tokens,
        "stop_strings": ["</tool_call>"],
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=1.0, top_k=0, suppress_tokens=[pad_id])
    config = GenerationConfig(**gen_kwargs)

    def generate_turns(conversations: list[list[dict[str, Any]]]) -> list[tuple[str, dict[str, Any]]]:
        prompts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for msgs in conversations
        ]
        inputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(model.device)
        prefix_width = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            outputs = model.generate(**inputs, generation_config=config, tokenizer=tokenizer)

        results: list[tuple[str, dict[str, Any]]] = []
        for input_ids, attention, generated in zip(
            inputs["input_ids"].tolist(),
            inputs["attention_mask"].tolist(),
            outputs[:, prefix_width:].tolist(),
            strict=True,
        ):
            while generated and generated[-1] == pad_id:
                generated.pop()
            if not generated:
                raise RuntimeError("Model generation produced zero assistant tokens.")
            ended_with_eos = generated[-1] == eos_id
            visible = generated[:-1] if ended_with_eos else generated
            meta: dict[str, Any] = {"hit_token_cap": (not ended_with_eos) and (len(generated) == max_new_tokens)}
            if record_token_ids:
                meta["prefix_token_ids"] = [tok for tok, act in zip(input_ids, attention, strict=True) if act]
                meta["sampled_token_ids"] = generated
            results.append((tokenizer.decode(visible, skip_special_tokens=False), meta))
        return results

    return generate_turns


def _finalize(case: dict[str, Any], turns: list[dict[str, Any]], status: str, answer: str | None) -> dict[str, Any]:
    hit_titles = {
        normalize_title((hit["document"] if "document" in hit else hit)["title"])
        for turn in turns
        for hit in turn.get("hits", [])
    }
    expected = case.get("supporting_titles", [])
    matched = [title for title in expected if normalize_title(title) in hit_titles]
    return {
        **case,
        "status": status,
        "answer": answer,
        "exact_match": exact_match(answer, case["golden_answers"]),
        "searches": sum("hits" in turn for turn in turns),
        "matched_supporting_titles": matched,
        "all_supporting_titles_hit": (len(matched) == len(expected)) if expected else None,
        "turns": turns,
    }


def rollout_batch(
    cases: list[dict[str, Any]],
    generate_turns: TurnGenerator,
    retriever: BM25Client,
    *,
    max_searches: int = 3,
    remind_at_limit: bool = True,
) -> list[dict[str, Any]]:
    """Run multi-turn search rollouts in lockstep batches with one batched BM25 call per round."""
    states = [
        {"case": case, "messages": [m.copy() for m in case["messages"]], "turns": [], "result": None}
        for case in cases
    ]

    for step in range(max_searches + 1):
        active = [s for s in states if s["result"] is None]
        if not active:
            break
        answer_only = step == max_searches
        if answer_only and remind_at_limit:
            for s in active:
                s["messages"].append({"role": "user", "content": BUDGET_REMINDER})

        replies = generate_turns([s["messages"] for s in active])
        pending_searches: list[tuple[dict[str, Any], dict[str, Any], str]] = []

        for s, (content, meta) in zip(active, replies, strict=True):
            turn: dict[str, Any] = {"assistant": content, **meta}
            s["turns"].append(turn)

            try:
                query = parse_query(content)
            except ValueError as exc:
                turn["error"] = str(exc)
                s["result"] = _finalize(s["case"], s["turns"], "invalid_tool_call", None)
                continue

            if query is None:
                answer = extract_answer(content)
                status = "answered" if answer else ("generation_limit" if turn.get("hit_token_cap") else "missing_boxed_answer")
                s["result"] = _finalize(s["case"], s["turns"], status, answer)
                continue

            turn["query"] = query
            if answer_only:
                s["result"] = _finalize(s["case"], s["turns"], "search_limit", None)
                continue
            pending_searches.append((s, turn, query))

        if pending_searches:
            retrieved = retriever.retrieve_batch([q for _, _, q in pending_searches])
            for (s, turn, _), (hits, _) in zip(pending_searches, retrieved, strict=True):
                obs = format_observation(hits)
                turn.update({"hits": hits, "observation": obs})
                s["messages"].extend([{"role": "assistant", "content": turn["assistant"]}, {"role": "tool", "content": obs}])

    return [s["result"] for s in states]
