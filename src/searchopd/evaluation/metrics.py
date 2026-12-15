"""Evaluation metrics: EM, strict/final format rates, search stats, paired bootstrap, and group variance."""

from __future__ import annotations

from collections import Counter
from random import Random
from typing import Any

from searchopd.rewards.search_reward import RewardConfig, compute_tiered_reward


def summarize_predictions(
    records_by_id: dict[str, dict[str, Any]],
    cases: list[dict[str, Any]],
    *,
    sources: tuple[str, ...] = ("nq", "hotpotqa"),
    reward_cfg: RewardConfig | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate EM, strict/final format rates, search depth, and HotpotQA dual-title recall."""
    report: dict[str, dict[str, Any]] = {}
    for source in (*sources, "overall"):
        rows = [records_by_id[c["id"]] for c in cases if source == "overall" or c["data_source"] == source]
        if not rows:
            continue
        n = len(rows)
        statuses = Counter(r["status"] for r in rows)
        em = sum(bool(r["exact_match"]) for r in rows)
        tiered = [compute_tiered_reward(r, reward_cfg) for r in rows]
        strict_fmt = sum(bool(t["structure_format_valid"]) for t in tiered)
        final_fmt = sum(bool(t["final_format_valid"]) for t in tiered)

        entry: dict[str, Any] = {
            "questions": n,
            "exact_match": em,
            "em_pct": round(100.0 * em / n, 2),
            "structure_format_pct": round(100.0 * strict_fmt / n, 2),
            "final_format_pct": round(100.0 * final_fmt / n, 2),
            "answered_pct": round(100.0 * statuses.get("answered", 0) / n, 2),
            "valid_search": sum(r["searches"] > 0 for r in rows),
            "mean_searches": round(sum(r["searches"] for r in rows) / n, 4),
            "status_counts": dict(statuses),
        }
        if source == "hotpotqa":
            entry["both_title_hits"] = sum(r.get("all_supporting_titles_hit") is True for r in rows)
        report[source] = entry
    return report


def paired_comparison(
    before_by_id: dict[str, dict[str, Any]],
    after_by_id: dict[str, dict[str, Any]],
    cases: list[dict[str, Any]],
    *,
    before_label: str = "before",
    after_label: str = "after",
    sources: tuple[str, ...] = ("nq", "hotpotqa"),
    bootstrap_draws: int = 10000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Same-question EM delta, corrected/regressed IDs, and stratified 95% bootstrap CI."""
    before_sum = summarize_predictions(before_by_id, cases, sources=sources)
    after_sum = summarize_predictions(after_by_id, cases, sources=sources)
    ids_by_src = {src: [c["id"] for c in cases if c["data_source"] == src] for src in sources}

    report: dict[str, dict[str, Any]] = {}
    for source in (*sources, "overall"):
        groups = [ids_by_src[s] for s in sources] if source == "overall" else [ids_by_src[source]]
        all_ids = [qid for grp in groups for qid in grp]
        if not all_ids:
            continue
        strata = [
            [int(bool(after_by_id[q]["exact_match"])) - int(bool(before_by_id[q]["exact_match"])) for q in grp]
            for grp in groups
        ]
        total = len(all_ids)
        delta_pp = sum(sum(g) for g in strata) * 100.0 / total
        rng = Random(seed)
        draws = sorted(sum(sum(rng.choices(g, k=len(g))) for g in strata) * 100.0 / total for _ in range(bootstrap_draws))
        report[source] = {
            "questions": total,
            before_label: before_sum[source],
            after_label: after_sum[source],
            "em_delta_pp": round(delta_pp, 2),
            "paired_em_delta_ci95_pp": [round(draws[int(0.025 * bootstrap_draws) - 1], 2), round(draws[int(0.975 * bootstrap_draws) - 1], 2)],
            "corrected": [q for q in all_ids if not before_by_id[q]["exact_match"] and after_by_id[q]["exact_match"]],
            "regressed": [q for q in all_ids if before_by_id[q]["exact_match"] and not after_by_id[q]["exact_match"]],
        }
    return report


def rescore_group_variance(groups: list[list[dict[str, Any]]], *, reward_cfg: RewardConfig | None = None) -> dict[str, Any]:
    """Compare zero-variance (all-tied) group ratio under pure EM vs tiered format+EM reward."""
    same_em = same_tiered = broken_ties = 0
    for group in groups:
        em_tied = len({int(bool(r["exact_match"])) for r in group}) == 1
        tiered_tied = len({compute_tiered_reward(r, reward_cfg)["reward"] for r in group}) == 1
        same_em += em_tied
        same_tiered += tiered_tied
        broken_ties += em_tied and not tiered_tied
    total = len(groups)
    return {
        "groups": total,
        "same_em_pct": round(100.0 * same_em / total, 2) if total else 0.0,
        "same_tiered_pct": round(100.0 * same_tiered / total, 2) if total else 0.0,
        "broken_ties": broken_ties,
    }
