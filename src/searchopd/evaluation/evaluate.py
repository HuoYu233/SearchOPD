"""Stage 3: Held-out multi-turn search evaluation and head-to-head paired comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from searchopd.config import load_yaml, write_json
from searchopd.data.dataset import load_qa_cases
from searchopd.env.rollout import build_hf_generator, rollout_batch
from searchopd.evaluation.metrics import paired_comparison, summarize_predictions
from searchopd.models.qwen import load_peft_adapter, load_shared_tokenizer
from searchopd.retrieval.client import BM25Client


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                records[row["id"]] = row
    return records


def run_evaluation(
    cfg: dict[str, Any],
    *,
    adapter_path: Path,
    run_name: str,
    compare_jsonl: Path | None = None,
    compare_name: str = "sft",
) -> dict[str, Any]:
    model_cfg, data_cfg, eval_cfg = cfg["model"], cfg["data"], cfg["eval"]
    sources = tuple(data_cfg.get("sources", ("nq", "hotpotqa")))
    tokenizer = load_shared_tokenizer(model_cfg["student_path"], model_cfg.get("teacher_path"))
    cases = load_qa_cases(
        data_cfg["test_file"],
        sources=sources,
        prompt_search_limit=eval_cfg.get("prompt_search_limit"),
        limit_per_source=data_cfg.get("limit_per_source"),
    )

    retriever = BM25Client(eval_cfg["retriever_url"], topk=int(eval_cfg.get("topk", 3)))
    out_dir = Path(eval_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    journal_path = out_dir / f"{run_name}.jsonl"

    records = load_jsonl(journal_path)
    pending = [c for c in cases if c["id"] not in records]
    if pending:
        model = load_peft_adapter(
            model_cfg["student_path"],
            adapter_path,
            is_trainable=False,
            attn_implementation=str(model_cfg.get("attn_implementation", "sdpa")),
        )
        generator = build_hf_generator(
            model,
            tokenizer,
            max_new_tokens=int(eval_cfg.get("max_new_tokens", 256)),
            do_sample=False,
            record_token_ids=False,
        )
        batch_size = int(eval_cfg.get("batch_size", 16))
        with journal_path.open("a", encoding="utf-8") as stream:
            for start in range(0, len(pending), batch_size):
                results = rollout_batch(
                    pending[start : start + batch_size],
                    generator,
                    retriever,
                    max_searches=int(eval_cfg.get("max_searches", 4)),
                    remind_at_limit=bool(eval_cfg.get("remind_at_limit", False)),
                )
                for row in results:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    records[row["id"]] = row

    metrics: dict[str, Any] = {run_name: summarize_predictions(records, cases, sources=sources)}
    if compare_jsonl is not None:
        baseline = load_jsonl(compare_jsonl)
        metrics[f"{run_name}_vs_{compare_name}"] = paired_comparison(
            baseline,
            records,
            cases,
            before_label=compare_name,
            after_label=run_name,
            sources=sources,
            bootstrap_draws=int(eval_cfg.get("bootstrap_draws", 10000)),
            seed=int(eval_cfg.get("seed", 42)),
        )

    write_json(out_dir / f"{run_name}_metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/eval.yaml"))
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--compare-jsonl", type=Path, default=None)
    parser.add_argument("--compare-name", type=str, default="sft")
    args = parser.parse_args()
    run_evaluation(
        load_yaml(args.config),
        adapter_path=args.adapter,
        run_name=args.name,
        compare_jsonl=args.compare_jsonl,
        compare_name=args.compare_name,
    )


if __name__ == "__main__":
    main()
