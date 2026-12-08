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
from rag_service.retrieval import elapsed_ms
from rag_service.settings import Settings

SCHEMES = ("bm25",)
BM25_TOP_K = 50
FINAL_TOP_K = 10


@dataclass
class EvaluationAttempt:
    payload: dict[str, Any] = field(default_factory=dict)
    error_stage: str | None = None
    error_summary: str | None = None
    retryable: bool = False


async def evaluate_retrieval(
    sessions: async_sessionmaker[AsyncSession],
    index: MilvusIndex,
    case: EvaluationCase,
    settings: Settings,
) -> EvaluationAttempt:
    started = checkpoint = perf_counter()
    timings = {}
    stage = "recall"
    attempt = EvaluationAttempt()
    try:
        async with asyncio.timeout(settings.worker_attempt_timeout_seconds):
            ids = await index.bm25_search(case.query, case.category, BM25_TOP_K)
            timings[stage] = elapsed_ms(checkpoint)
            stage = "postgres"
            checkpoint = perf_counter()
            records = {}
            if ids:
                statement = select(KnowledgeChunk).where(
                    KnowledgeChunk.id.in_(ids), KnowledgeChunk.status == KnowledgeStatus.INDEXED
                )
                if case.category is not None:
                    statement = statement.where(KnowledgeChunk.category == case.category)
                async with sessions() as session:
                    records = {record.id: record for record in await session.scalars(statement)}
            timings[stage] = elapsed_ms(checkpoint)
            ranked = [records[knowledge_id] for knowledge_id in dict.fromkeys(ids) if knowledge_id in records]
            attempt.payload["results"] = [
                {"knowledge_id": record.id, "rank": rank, "category": record.category,
                 "questions": record.questions, "answer": record.answer}
                for rank, record in enumerate(ranked[:FINAL_TOP_K], 1)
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
