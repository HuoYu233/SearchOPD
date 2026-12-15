"""HTTP client for the local Wiki-18 BM25 retrieval service."""

from __future__ import annotations

import json
from time import perf_counter
from typing import Any
from urllib.request import Request, urlopen


def format_observation(hits: list[dict[str, Any]]) -> str:
    """Render top-k BM25 hits into the tool-response text expected by the agent."""
    lines = []
    for idx, hit in enumerate(hits, start=1):
        doc = hit["document"] if "document" in hit else hit
        lines.append(f"Doc {idx}(Title: {json.dumps(doc['title'], ensure_ascii=False)}) {doc['text']}")
    return "\n".join(lines) or "No passages retrieved."


class BM25Client:
    """Thin batched HTTP client for `/health` and `/retrieve`."""

    def __init__(self, base_url: str = "http://127.0.0.1:8766", *, topk: int = 3, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.topk = topk
        self.timeout = timeout

    def health(self) -> dict[str, Any]:
        with urlopen(f"{self.base_url}/health", timeout=min(self.timeout, 10.0)) as response:
            return json.load(response)

    def retrieve_batch(
        self,
        queries: list[str],
        *,
        topk: int | None = None,
        return_scores: bool = True,
    ) -> list[tuple[list[dict[str, Any]], dict[str, float]]]:
        """Issue batched BM25 queries (chunked at 64 to respect the server schema)."""
        if not queries:
            return []
        k = topk or self.topk
        output: list[tuple[list[dict[str, Any]], dict[str, float]]] = []
        for start in range(0, len(queries), 64):
            chunk = queries[start : start + 64]
            payload = json.dumps({"queries": chunk, "topk": k, "return_scores": return_scores}).encode("utf-8")
            request = Request(
                f"{self.base_url}/retrieve",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            started = perf_counter()
            with urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
            roundtrip_ms = round((perf_counter() - started) * 1000, 2)
            for hits, server_ms in zip(data["result"], data["latency_ms"], strict=True):
                output.append((hits, {"server_ms": float(server_ms), "roundtrip_ms": roundtrip_ms}))
        return output

    def retrieve(self, query: str, *, topk: int | None = None) -> tuple[list[dict[str, Any]], dict[str, float]]:
        return self.retrieve_batch([query], topk=topk)[0]
