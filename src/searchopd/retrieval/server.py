"""CPU Wiki-18 BM25 retrieval service powered by FastAPI and Anserini 0.22.1 via JPype."""

from __future__ import annotations

import argparse
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import List, Optional

import jpype
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

from searchopd.config import load_yaml
from searchopd.retrieval.wiki18 import Wiki18Corpus


class QueryRequest(BaseModel):
    queries: List[str] = Field(min_length=1, max_length=64)
    topk: Optional[int] = Field(default=None, ge=1, le=100)
    return_scores: bool = False


def build_app(
    index_dir: Path,
    corpus_dir: Path,
    anserini_jar: Path,
    *,
    default_topk: int = 3,
    jvm_max_heap: str = "1024m",
    jvm_threads: int = 4,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not jpype.isJVMStarted():
            jpype.startJVM(
                f"-Xmx{jvm_max_heap}",
                f"-XX:ActiveProcessorCount={jvm_threads}",
                "-XX:-UsePerfData",
                f"-Djava.io.tmpdir={tempfile.gettempdir()}",
                classpath=[str(anserini_jar)],
                convertStrings=True,
            )
        searcher = jpype.JClass("io.anserini.search.SimpleSearcher")(str(index_dir))
        try:
            with Wiki18Corpus(corpus_dir) as corpus:
                if searcher.get_total_num_docs() != corpus.count:
                    raise RuntimeError("BM25 index and corpus document counts disagree.")
                app.state.searcher = searcher
                app.state.corpus = corpus
                yield
        finally:
            searcher.close()

    app = FastAPI(title="SearchOPD Wiki-18 BM25 Retriever", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"searcher": "Anserini 0.22.1 BM25", "default_topk": default_topk, "documents": app.state.corpus.count}

    @app.post("/retrieve")
    def retrieve(request: QueryRequest) -> dict:
        k = request.topk or default_topk
        results, latency_ms = [], []
        for query in request.queries:
            started = perf_counter()
            hits = app.state.searcher.search(query, k) if query.strip() else []
            docs = [
                {"document": app.state.corpus.get(hit.docid), "score": float(hit.score)}
                if request.return_scores
                else app.state.corpus.get(hit.docid)
                for hit in hits
            ]
            results.append(docs)
            latency_ms.append(round((perf_counter() - started) * 1000, 2))
        return {"result": results, "latency_ms": latency_ms}

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/retrieval.yaml"))
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    app = build_app(
        Path(cfg["index_dir"]),
        Path(cfg["corpus_dir"]),
        Path(cfg["anserini_jar"]),
        default_topk=int(cfg.get("default_topk", 3)),
        jvm_max_heap=str(cfg.get("jvm_max_heap", "1024m")),
        jvm_threads=int(cfg.get("jvm_threads", 4)),
    )
    try:
        uvicorn.run(app, host=str(cfg.get("host", "127.0.0.1")), port=int(cfg.get("port", 8766)))
    finally:
        if jpype.isJVMStarted():
            jpype.shutdownJVM()


if __name__ == "__main__":
    main()
