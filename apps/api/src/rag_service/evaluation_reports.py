from enum import StrEnum
from math import ceil
from statistics import mean
from typing import Any

from rag_service.db.evaluation import EvaluationCase, EvaluationResult, ResultStatus
from rag_service.evaluation_retrieval import FINAL_TOP_K, RRF, RRF_RERANK


class DiagnosticReason(StrEnum):
    MISS = "miss"
    STATE_FILTERED = "state_filtered"
    CATEGORY_MISMATCH = "category_mismatch"
    RERANK_DROPPED = "rerank_dropped"
    FAILED = "failed"


def diagnose(case: EvaluationCase, result: EvaluationResult) -> list[dict]:
    if result.status not in (ResultStatus.SUCCEEDED, ResultStatus.FAILED):
        return []

    payload = result.payload or {}
    excluded = {
        candidate["knowledge_id"]: candidate["filter_reason"]
        for candidate in payload.get("recall_candidates", [])
        if candidate.get("filter_reason") in (DiagnosticReason.STATE_FILTERED, DiagnosticReason.CATEGORY_MISMATCH)
    }
    reasons = [{"reason": reason, "knowledge_id": knowledge_id} for knowledge_id, reason in excluded.items()]
    if result.status == ResultStatus.FAILED:
        return [*reasons, {"reason": DiagnosticReason.FAILED, "knowledge_id": None}]

    returned = {hit["knowledge_id"] for hit in payload["results"]}
    before_rerank = {
        candidate["knowledge_id"] for candidate in payload.get("filtered_candidates", [])
        if candidate["rank"] <= FINAL_TOP_K
    } if result.scheme == RRF_RERANK else set()
    for knowledge_id in case.expected_knowledge_ids:
        if knowledge_id in returned or knowledge_id in excluded:
            continue
        reason = DiagnosticReason.RERANK_DROPPED if knowledge_id in before_rerank else DiagnosticReason.MISS
        reasons.append({"reason": reason, "knowledge_id": knowledge_id})
    return reasons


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
            "diagnostics": diagnose(case, result),
            "error_stage": result.error_stage,
            "error_summary": result.error_summary,
            **(result.payload or {}),
        }
    return list(cases.values())



def fusion_recall(case: EvaluationCase, result: EvaluationResult) -> float | None:
    if result.scheme != RRF or result.status not in (ResultStatus.SUCCEEDED, ResultStatus.FAILED):
        return None
    expected = set(case.expected_knowledge_ids)
    candidates = (result.payload or {}).get("recall_candidates")
    if not expected or candidates is None:
        return None
    recalled = {candidate["knowledge_id"] for candidate in candidates}
    return len(expected.intersection(recalled)) / len(expected)


def scheme_report(scheme: str, rows: list[tuple[EvaluationCase, EvaluationResult]]) -> dict:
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
    report = {
        "hit_at_10": metric(hits),
        "recall_at_10": metric(recalls),
        "mrr_at_10": metric(reciprocal_ranks),
        "p95_ms": {
            "value": latencies[ceil(0.95 * len(latencies)) - 1] if latencies else None,
            "sample_count": len(latencies),
        },
        "error_rate": metric(errors),
    }
    if scheme == RRF:
        report["fusion_recall_at_50"] = metric([
            coverage for case, result in rows if (coverage := fusion_recall(case, result)) is not None
        ])
    return report
