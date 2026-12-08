import asyncio
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag_service.db.evaluation import EvaluationCase
from rag_service.db.models import KnowledgeChunk, KnowledgeStatus
from rag_service.integrations.errors import UpstreamError
from rag_service.integrations.milvus import MilvusIndex
from rag_service.integrations.siliconflow import SiliconFlow
from rag_service.knowledge_text import format_retrieval_text
from rag_service.retrieval import elapsed_ms
from rag_service.settings import Settings

BM25 = "bm25"
DENSE = "dense"
RRF = "rrf"
RRF_RERANK = "rrf_rerank"
SCHEMES = (BM25, DENSE, RRF, RRF_RERANK)
BM25_TOP_K = 50
DENSE_TOP_K = 50
FUSION_TOP_K = 50
FINAL_TOP_K = 10


@dataclass
class EvaluationAttempt:
    payload: dict[str, Any] = field(default_factory=dict)
    error_stage: str | None = None
    error_summary: str | None = None
    retryable: bool = False


async def load_candidates(
    sessions: async_sessionmaker[AsyncSession],
    candidates: list[dict],
    category: str | None,
) -> tuple[list[KnowledgeChunk], list[dict]]:
    if not candidates:
        return [], []
    ids = [candidate["knowledge_id"] for candidate in candidates]
    async with sessions() as session:
        records = {record.id: record for record in await session.scalars(
            select(KnowledgeChunk).where(KnowledgeChunk.id.in_(ids))
        )}

    available, filtered = [], []
    for candidate in candidates:
        knowledge_id = candidate["knowledge_id"]
        record = records.get(knowledge_id)
        if record is None:
            candidate["filter_reason"] = "missing_knowledge"
        elif category is not None and record.category != category:
            candidate["filter_reason"] = "category_mismatch"
        elif record.status != KnowledgeStatus.INDEXED:
            candidate["filter_reason"] = "state_filtered"
        else:
            available.append(record)
            filtered.append({"knowledge_id": knowledge_id, "rank": len(available), "recall_rank": candidate["rank"]})
    return available, filtered


def final_hit(record: KnowledgeChunk, rank: int, rerank_score: float | None) -> dict:
    hit = {
        "knowledge_id": record.id, "rank": rank, "category": record.category,
        "questions": record.questions, "answer": record.answer,
    }
    if rerank_score is not None:
        hit["rerank_score"] = rerank_score
    return hit


async def evaluate_retrieval(
    sessions: async_sessionmaker[AsyncSession],
    index: MilvusIndex,
    models: SiliconFlow,
    case: EvaluationCase,
    scheme: str,
    settings: Settings,
) -> EvaluationAttempt:
    if scheme not in SCHEMES:
        raise ValueError(f"Unknown evaluation scheme: {scheme}")
    started = checkpoint = perf_counter()
    timings = {}
    stage = "recall"
    attempt = EvaluationAttempt()
    try:
        async with asyncio.timeout(settings.worker_attempt_timeout_seconds):
            if scheme == BM25:
                ids = await index.bm25_search(case.query, case.category, BM25_TOP_K)
            else:
                stage = "embedding"
                vector = await models.embed(case.query)
                timings[stage] = elapsed_ms(checkpoint)

                stage = "recall"
                checkpoint = perf_counter()
                if scheme == DENSE:
                    ids = await index.dense_search(vector, case.category, DENSE_TOP_K)
                else:
                    ids = await index.hybrid_search(
                        vector, case.query, case.category, dense_top_k=DENSE_TOP_K,
                        bm25_top_k=BM25_TOP_K, fusion_top_k=FUSION_TOP_K,
                    )
            timings[stage] = elapsed_ms(checkpoint)
            candidates = [
                {"knowledge_id": knowledge_id, "rank": rank}
                for rank, knowledge_id in enumerate(dict.fromkeys(ids), 1)
            ]
            attempt.payload["recall_candidates"] = candidates

            stage = "postgres"
            checkpoint = perf_counter()
            available, filtered = await load_candidates(sessions, candidates, case.category)
            timings[stage] = elapsed_ms(checkpoint)
            attempt.payload["filtered_candidates"] = filtered

            order = list(range(len(available)))
            if scheme == RRF_RERANK and available:
                stage = "rerank"
                checkpoint = perf_counter()
                documents = [format_retrieval_text(record.questions, record.answer) for record in available]
                ranking = await models.rerank(case.query, documents, len(documents))
                order = [hit.index for hit in ranking]
                for rerank_rank, hit in enumerate(ranking, 1):
                    filtered[hit.index].update(rerank_rank=rerank_rank, rerank_score=hit.score)
                timings[stage] = elapsed_ms(checkpoint)

            attempt.payload["results"] = [
                final_hit(available[position], rank, filtered[position].get("rerank_score"))
                for rank, position in enumerate(order[:FINAL_TOP_K], 1)
            ]
    except UpstreamError as error:
        attempt.error_stage, attempt.error_summary, attempt.retryable = stage, str(error), error.retryable
    except TimeoutError:
        attempt.error_stage, attempt.error_summary, attempt.retryable = stage, "检索阶段调用超时。", True
    except (SQLAlchemyError, OSError):
        attempt.error_stage, attempt.error_summary, attempt.retryable = stage, "无法从 PostgreSQL 读取知识原文。", True

    if attempt.error_stage is not None:
        timings[stage] = elapsed_ms(checkpoint)
    timings["total"] = elapsed_ms(started)
    attempt.payload["timings_ms"] = timings
    return attempt
