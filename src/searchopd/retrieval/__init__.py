"""Wiki-18 O(1) corpus reader, CPU Anserini BM25 server, and batched HTTP client."""

from searchopd.retrieval.client import BM25Client, format_observation
from searchopd.retrieval.wiki18 import Wiki18Corpus

__all__ = ["BM25Client", "Wiki18Corpus", "format_observation"]
