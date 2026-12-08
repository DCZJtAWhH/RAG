from math import ceil
from statistics import mean
from typing import Any

from rag_service.db.evaluation import EvaluationCase, EvaluationResult, ResultStatus


def metric(values: list[float]) -> dict:
    return {"value": mean(values) if values else None, "sample_count": len(values)}


def case_outcome(case: EvaluationCase, result: EvaluationResult) -> str | None:
    if result.status == ResultStatus.FAILED:
        return "failed"
    if result.status != ResultStatus.SUCCEEDED:
        return None
    if not case.expected_knowledge_ids:
        return "out_of_corpus"
    results = result.payload["results"]
    if not results:
        return "empty"
    if any(item["knowledge_id"] in case.expected_knowledge_ids for item in results):
        return "hit"
    return "miss"


def case_report(rows: list[tuple[EvaluationCase, EvaluationResult]]) -> list[dict]:
    cases: dict[str, dict[str, Any]] = {}
    for case, result in rows:
        entry = cases.setdefault(case.case_id, {
            "case_id": case.case_id, "query": case.query, "category": case.category,
            "tags": case.tags, "expected_knowledge_ids": case.expected_knowledge_ids, "results": {},
        })
        entry["results"][result.scheme] = {
            "status": result.status,
            "outcome": case_outcome(case, result),
            "error_stage": result.error_stage,
            "error_summary": result.error_summary,
            **(result.payload or {}),
        }
    return list(cases.values())


def scheme_report(rows: list[tuple[EvaluationCase, EvaluationResult]]) -> dict:
    hits, recalls, reciprocal_ranks, latencies, errors = [], [], [], [], []
    for case, result in rows:
        if result.status == ResultStatus.FAILED:
            errors.append(1)
        elif result.status == ResultStatus.SUCCEEDED:
            errors.append(0)
            latencies.append(result.payload["timings_ms"]["total"])
            expected = set(case.expected_knowledge_ids)
            if not expected:
                continue
            matched = {
                item["knowledge_id"]: item["rank"] for item in result.payload["results"]
                if item["knowledge_id"] in expected
            }
            hits.append(int(bool(matched)))
            recalls.append(len(matched) / len(expected))
            reciprocal_ranks.append(1 / min(matched.values()) if matched else 0)
    latencies.sort()
    return {
        "hit_at_10": metric(hits),
        "recall_at_10": metric(recalls),
        "mrr_at_10": metric(reciprocal_ranks),
        "p95_ms": {
            "value": latencies[ceil(0.95 * len(latencies)) - 1] if latencies else None,
            "sample_count": len(latencies),
        },
        "error_rate": metric(errors),
    }
