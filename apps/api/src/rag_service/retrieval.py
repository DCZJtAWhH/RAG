from time import perf_counter
from unicodedata import normalize

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from rag_service.db.models import KnowledgeChunk, KnowledgeStatus
from rag_service.dependencies import AppSettings, DatabaseSession
from rag_service.integrations.errors import UpstreamError
from rag_service.knowledge import RequiredText
from rag_service.knowledge_text import format_retrieval_text
from rag_service.settings import BGE_M3_TEXT_MAX_BYTES

router = APIRouter(prefix="/api/v1/retrieval", tags=["retrieval"])


class SearchRequest(BaseModel):
    query: RequiredText
    category: RequiredText | None = None


class SearchResult(BaseModel):
    knowledge_id: int
    category: str
    questions: list[str]
    answer: str
    fusion_rank: int
    rerank_score: float


class SearchTopK(BaseModel):
    dense: int
    bm25: int
    fusion: int
    rerank: int


class CandidateCounts(BaseModel):
    fused: int
    indexed: int
    returned: int


class SearchTimings(BaseModel):
    embedding: float = 0
    recall: float = 0
    postgres: float = 0
    rerank: float = 0
    total: float = 0


class SearchDebug(BaseModel):
    top_k: SearchTopK
    candidate_counts: CandidateCounts
    timings_ms: SearchTimings


class SearchResponse(BaseModel):
    results: list[SearchResult]
    debug: SearchDebug


def validate_search_text(value: str, label: str, max_bytes: int, *, normalize_for_model: bool = False) -> None:
    try:
        byte_length = len(value.encode("utf-8"))
        if normalize_for_model:
            byte_length = max(byte_length, len(normalize("NFKC", value).encode("utf-8")))
    except UnicodeEncodeError:
        raise HTTPException(status_code=422, detail=f"{label}包含无效字符。") from None
    if "\0" in value or byte_length > max_bytes:
        raise HTTPException(status_code=422, detail=f"{label}须为有效文本且不超过 {max_bytes} 个 UTF-8 字节。")


def elapsed_ms(started: float) -> float:
    return round((perf_counter() - started) * 1000, 2)


@router.post("/search", response_model=SearchResponse)
async def search(
    body: SearchRequest, request: Request, session: DatabaseSession, settings: AppSettings
) -> SearchResponse:
    validate_search_text(body.query, "查询", BGE_M3_TEXT_MAX_BYTES, normalize_for_model=True)
    if body.category is not None:
        validate_search_text(body.category, "分类", settings.knowledge_category_max_bytes)

    timings = SearchTimings()
    started = checkpoint = perf_counter()
    try:
        vector = await request.app.state.models.embed(body.query)
    except UpstreamError as error:
        raise HTTPException(status_code=502, detail={"stage": "embedding", "message": str(error)}) from error
    timings.embedding = elapsed_ms(checkpoint)

    checkpoint = perf_counter()
    try:
        ids = await request.app.state.index.hybrid_search(vector, body.query, body.category)
    except UpstreamError as error:
        raise HTTPException(status_code=502, detail={"stage": "recall", "message": str(error)}) from error
    timings.recall = elapsed_ms(checkpoint)

    candidates = []
    if ids:
        checkpoint = perf_counter()
        statement = select(KnowledgeChunk).where(
            KnowledgeChunk.id.in_(ids), KnowledgeChunk.status == KnowledgeStatus.INDEXED
        )
        if body.category is not None:
            statement = statement.where(KnowledgeChunk.category == body.category)
        try:
            async with session.begin():
                records = {record.id: record for record in await session.scalars(statement)}
        except SQLAlchemyError as error:
            raise HTTPException(
                status_code=503, detail={"stage": "postgres", "message": "无法从 PostgreSQL 读取知识原文。"}
            ) from error
        candidates = [(rank, records[knowledge_id]) for rank, knowledge_id in enumerate(ids, 1) if knowledge_id in records]
        timings.postgres = elapsed_ms(checkpoint)

    results = []
    if candidates:
        checkpoint = perf_counter()
        documents = [format_retrieval_text(record.questions, record.answer) for _, record in candidates]
        try:
            ranked = await request.app.state.models.rerank(
                body.query, documents, min(settings.retrieval_rerank_top_k, len(candidates))
            )
        except UpstreamError as error:
            raise HTTPException(status_code=502, detail={"stage": "rerank", "message": str(error)}) from error
        for hit in ranked:
            fusion_rank, record = candidates[hit.index]
            results.append(
                SearchResult(
                    knowledge_id=record.id,
                    category=record.category,
                    questions=record.questions,
                    answer=record.answer,
                    fusion_rank=fusion_rank,
                    rerank_score=hit.score,
                )
            )
        timings.rerank = elapsed_ms(checkpoint)

    timings.total = elapsed_ms(started)
    return SearchResponse(
        results=results,
        debug=SearchDebug(
            top_k=SearchTopK(
                dense=settings.retrieval_dense_top_k,
                bm25=settings.retrieval_bm25_top_k,
                fusion=settings.retrieval_fusion_top_k,
                rerank=settings.retrieval_rerank_top_k,
            ),
            candidate_counts=CandidateCounts(fused=len(ids), indexed=len(candidates), returned=len(results)),
            timings_ms=timings,
        ),
    )
