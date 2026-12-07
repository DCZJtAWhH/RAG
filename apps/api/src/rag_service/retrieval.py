from unicodedata import normalize

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy import select

from rag_service.db.models import KnowledgeChunk, KnowledgeStatus
from rag_service.dependencies import AppSettings, DatabaseSession
from rag_service.integrations.errors import UpstreamError
from rag_service.knowledge import RequiredText
from rag_service.settings import BGE_M3_TEXT_MAX_BYTES

router = APIRouter(prefix="/api/v1/retrieval", tags=["retrieval"])


class SearchRequest(BaseModel):
    query: RequiredText


class SearchResult(BaseModel):
    knowledge_id: int
    category: str
    questions: list[str]
    answer: str


class SearchResponse(BaseModel):
    results: list[SearchResult]


@router.post("/search", response_model=SearchResponse)
async def search(
    body: SearchRequest, request: Request, session: DatabaseSession, settings: AppSettings
) -> SearchResponse:
    query = body.query
    try:
        query_bytes = max(len(query.encode("utf-8")), len(normalize("NFKC", query).encode("utf-8")))
    except UnicodeEncodeError:
        raise HTTPException(status_code=422, detail="查询包含无效字符。") from None
    if "\0" in query or query_bytes > BGE_M3_TEXT_MAX_BYTES:
        raise HTTPException(status_code=422, detail=f"查询须为有效文本且不超过 {BGE_M3_TEXT_MAX_BYTES} 个 UTF-8 字节。")

    try:
        vector = await request.app.state.models.embed(query)
    except UpstreamError as error:
        raise HTTPException(status_code=502, detail={"stage": "embedding", "message": str(error)}) from error
    try:
        ids = await request.app.state.index.search_dense(vector, settings.retrieval_dense_top_k)
    except UpstreamError as error:
        raise HTTPException(status_code=502, detail={"stage": "recall", "message": str(error)}) from error
    if not ids:
        return SearchResponse(results=[])

    indexed = await session.scalars(
        select(KnowledgeChunk).where(KnowledgeChunk.id.in_(ids), KnowledgeChunk.status == KnowledgeStatus.INDEXED)
    )
    records = {record.id: record for record in indexed}
    return SearchResponse(
        results=[
            SearchResult(knowledge_id=record.id, category=record.category, questions=record.questions, answer=record.answer)
            for knowledge_id in ids
            if (record := records.get(knowledge_id)) is not None
        ]
    )
