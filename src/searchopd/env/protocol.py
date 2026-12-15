"""Tool-call JSON parsing, boxed answer extraction, answer normalization, and prompt formatting."""

from __future__ import annotations

import json
import re
import string
import unicodedata
from typing import Any

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
BOX_START_RE = re.compile(r"\\boxed\s*\{")
TEXT_WRAPPER_RE = re.compile(r"^\\(?:text|textrm|textbf|mathrm)\s*\{")
UNLIMITED_SEARCH_RE = re.compile(r"You can search as many times as (?:you|your) want\.")

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant that can use tools to answer questions. "
    "You have access to a search tool. When you need to look up information, "
    "call the search tool as described below.\n\n"
    "# Tools\n\n"
    "You may call one function at a time to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
    '<tool name="search" description="Search for information." args="{\\"query\\": string}" />\n'
    "</tools>\n\n"
    "For each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags.\n"
    "After a tool is executed, you will receive the tool result in a user message "
    "wrapped in <tool_response></tool_response> tags.\n"
    "<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n'
    "</tool_call>"
)

SEARCH_POLICY = (
    "Use at most {max_searches} search calls. Search when a specific fact needed for the answer is uncertain. "
    "For a multi-hop question, use the first results to identify a missing fact, then search for it directly. "
    "Once the evidence is sufficient, give the final answer."
)
BUDGET_REMINDER = (
    r"The search budget is exhausted. Answer the original question now using the results above. "
    r"End with Answer: \boxed{your answer}."
)


def with_search_policy(messages: list[dict[str, Any]], max_searches: int) -> list[dict[str, Any]]:
    """Inject an explicit search-turn cap into the user prompt."""
    updated = [msg.copy() for msg in messages]
    for msg in updated:
        if msg["role"] == "user":
            msg["content"], count = UNLIMITED_SEARCH_RE.subn(
                SEARCH_POLICY.format(max_searches=max_searches), msg["content"]
            )
            if count != 1:
                raise ValueError("Expected one unlimited-search instruction in the user prompt.")
            return updated
    raise ValueError("Search prompt has no user message.")


def parse_query(text: str) -> str | None:
    """Parse a single search `<tool_call>` JSON block; return None if no tool tags appear."""
    if "<tool_call>" not in text and "</tool_call>" not in text:
        return None
    calls = TOOL_CALL_RE.findall(text)
    if len(calls) != 1:
        raise ValueError("Expected exactly one complete <tool_call> block.")
    try:
        payload = json.loads(calls[0])
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed tool-call JSON: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("name") != "search":
        raise ValueError("Expected tool call with name='search'.")
    args = payload.get("arguments")
    query = args.get("query") if isinstance(args, dict) else None
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Expected a nonempty string arguments.query.")
    return query.strip()


def closing_brace(text: str, opening_idx: int) -> int | None:
    """Find the matching `}` for the `{` at `opening_idx`, handling nested and escaped braces."""
    depth, escaped = 0, False
    for idx in range(opening_idx, len(text)):
        ch = text[idx]
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx
    return None


def extract_answer(text: str) -> str | None:
    """Extract the last non-empty `\\boxed{...}` answer, unwrapping `\\text{...}` if present."""
    for match in reversed(list(BOX_START_RE.finditer(text))):
        end = closing_brace(text, match.end() - 1)
        if end is None:
            continue
        answer = text[match.end() : end].strip()
        while wrapper := TEXT_WRAPPER_RE.match(answer):
            if closing_brace(answer, wrapper.end() - 1) != len(answer) - 1:
                break
            answer = answer[wrapper.end() : -1].strip()
        if answer:
            return answer
    return None


def normalize_answer(text: str) -> str:
    """SQuAD-style normalization: lowercase, strip punctuation and English articles."""
    cleaned = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", cleaned).split())


def exact_match(answer: str | None, golden_answers: list[str]) -> bool:
    if answer is None:
        return False
    norm = normalize_answer(answer)
    return any(norm == normalize_answer(gold) for gold in golden_answers)


def normalize_title(title: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", title).replace("_", " ").casefold().split())
