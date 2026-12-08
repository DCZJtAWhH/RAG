from enum import StrEnum
from math import ceil
from statistics import mean
from typing import Any

from rag_service.db.evaluation import EvaluationCase, EvaluationResult, ResultStatus
from rag_service.evaluation_retrieval import FINAL_TOP_K, RRF, RRF_RERANK


ERROR_RATE = "error_rate"
P95 = "p95_ms"
FUSION_RECALL = "fusion_recall_at_50"
METRICS = ("hit_at_10", "recall_at_10", "mrr_at_10", P95, ERROR_RATE)

MetricSamples = dict[str, dict[str, float]]
CaseResults = list[tuple[EvaluationCase, EvaluationResult]]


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


def case_report(rows: CaseResults) -> list[dict]:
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


def scheme_samples(scheme: str, rows: CaseResults) -> MetricSamples:
    samples: MetricSamples = {name: {} for name in METRICS}
    if scheme == RRF:
        samples[FUSION_RECALL] = {}
    for case, result in rows:
        case_id = case.case_id
        if scheme == RRF and (coverage := fusion_recall(case, result)) is not None:
            samples[FUSION_RECALL][case_id] = coverage
        if result.status == ResultStatus.FAILED:
            samples[ERROR_RATE][case_id] = 1
        if result.status != ResultStatus.SUCCEEDED:
            continue
        samples[ERROR_RATE][case_id] = 0
        samples[P95][case_id] = result.payload["timings_ms"]["total"]
        expected = set(case.expected_knowledge_ids)
        if not expected:
            continue
        matched_ranks = {
            item["knowledge_id"]: item["rank"]
            for item in result.payload["results"] if item["knowledge_id"] in expected
        }
        samples["hit_at_10"][case_id] = int(bool(matched_ranks))
        samples["recall_at_10"][case_id] = len(matched_ranks) / len(expected)
        samples["mrr_at_10"][case_id] = 1 / min(matched_ranks.values()) if matched_ranks else 0
    return samples


def summarize_samples(samples: MetricSamples) -> dict:
    summary = {}
    for name, values in samples.items():
        if name == P95:
            latencies = sorted(values.values())
            summary[name] = {
                "value": latencies[ceil(0.95 * len(latencies)) - 1] if latencies else None,
                "sample_count": len(latencies),
            }
        else:
            summary[name] = metric(list(values.values()))
    return summary


def report_scope(schemes: list[str], rows: CaseResults) -> dict:
    by_scheme: dict[str, CaseResults] = {scheme: [] for scheme in schemes}
    for case, result in rows:
        by_scheme[result.scheme].append((case, result))
    samples = {scheme: scheme_samples(scheme, entries) for scheme, entries in by_scheme.items()}
    return {
        "schemes": {scheme: summarize_samples(values) for scheme, values in samples.items()},
        "sample_case_ids": {
            scheme: {name: list(case_values) for name, case_values in values.items()}
            for scheme, values in samples.items()
        },
    }


def run_report(schemes: list[str], rows: CaseResults) -> dict:
    tags: dict[str, CaseResults] = {}
    outside_corpus = []
    for case, result in rows:
        for tag in dict.fromkeys(case.tags):
            tags.setdefault(tag, []).append((case, result))
        if not case.expected_knowledge_ids:
            outside_corpus.append((case, result))
    return {
        **report_scope(schemes, rows),
        "by_tag": [{"tag": tag, **report_scope(schemes, entries)} for tag, entries in sorted(tags.items())],
        "out_of_corpus": case_report(outside_corpus),
    }


def compare_samples(participants: list[MetricSamples]) -> tuple[dict[str, list[str]], list[dict]]:
    first, *others = participants
    paired = {
        name: [
            case_id for case_id in values
            if all(case_id in participant[name] for participant in others)
        ]
        for name, values in first.items()
        if name != ERROR_RATE and all(name in participant for participant in others)
    }
    summaries = [
        summarize_samples({
            **{name: {case_id: samples[name][case_id] for case_id in case_ids}
               for name, case_ids in paired.items()},
            ERROR_RATE: samples[ERROR_RATE],
        })
        for samples in participants
    ]
    return paired, summaries
