from datetime import datetime
from typing import Annotated
from unicodedata import normalize

from fastapi import APIRouter, HTTPException, Path, Query
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy import func, select, update

from rag_service.db.models import KnowledgeChunk, KnowledgeStatus
from rag_service.dependencies import AppSettings, DatabaseSession
from rag_service.knowledge_text import format_retrieval_text
from rag_service.settings import Settings

router = APIRouter(prefix="/api/v1/knowledge", tags=["knowledge"])
RequiredText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, strict=True)]


class KnowledgeCreate(BaseModel):
    category: RequiredText
    questions: Annotated[list[RequiredText], Field(min_length=1)]
    answer: RequiredText


class KnowledgeRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    status: KnowledgeStatus
    category: str
    questions: list[str]
    answer: str
    attempt_count: int
    last_error: str | None
    next_retry_at: datetime | None
    updated_at: datetime
    indexed_at: datetime | None


class KnowledgePage(BaseModel):
    page: int
    page_size: int
    total: int
    items: list[KnowledgeRecord]


def validate_knowledge_text(knowledge: KnowledgeCreate, settings: Settings) -> None:
    fields = [
        (["category"], knowledge.category, settings.knowledge_category_max_bytes),
        (["answer"], knowledge.answer, settings.knowledge_answer_max_bytes),
        *(
            (["questions", index], question, settings.knowledge_question_max_bytes)
            for index, question in enumerate(knowledge.questions)
        ),
    ]
    errors = []
    for location, value, limit in fields:
        try:
            byte_length = len(value.encode("utf-8"))
        except UnicodeEncodeError:
            errors.append({"loc": ["body", *location], "msg": "文本包含无效字符"})
            continue
        if "\0" in value:
            errors.append({"loc": ["body", *location], "msg": "文本包含无效字符"})
        elif byte_length > limit:
            errors.append({"loc": ["body", *location], "msg": f"文本不能超过 {limit} 个 UTF-8 字节"})
    if errors:
        raise HTTPException(status_code=422, detail=errors)

    text = format_retrieval_text(knowledge.questions, knowledge.answer)
    limit = settings.knowledge_text_max_bytes
    if max(len(text.encode("utf-8")), len(normalize("NFKC", text).encode("utf-8"))) > limit:
        raise HTTPException(
            status_code=422,
            detail=[{"loc": ["body"], "msg": f"问法与答案组成的检索文本不能超过 {limit} 个 UTF-8 字节"}],
        )


@router.post("", response_model=KnowledgeRecord, status_code=201)
async def create_knowledge(
    knowledge: KnowledgeCreate, session: DatabaseSession, settings: AppSettings
) -> KnowledgeRecord:
    validate_knowledge_text(knowledge, settings)
    record = KnowledgeChunk(**knowledge.model_dump())
    session.add(record)
    await session.commit()
    return KnowledgeRecord.model_validate(record)


@router.post("/{knowledge_id}/retry", response_model=KnowledgeRecord)
async def retry_knowledge(
    knowledge_id: Annotated[int, Path(ge=1, le=2**63 - 1)], session: DatabaseSession
) -> KnowledgeRecord:
    now = func.now()
    record = await session.scalar(
        update(KnowledgeChunk)
        .where(KnowledgeChunk.id == knowledge_id, KnowledgeChunk.status == KnowledgeStatus.FAILED)
        .values(
            status=KnowledgeStatus.PENDING,
            attempt_count=0,
            last_error=None,
            next_retry_at=now,
            claim_token=None,
            lease_expires_at=None,
            indexed_at=None,
            updated_at=now,
        )
        .returning(KnowledgeChunk)
    )
    if record is None:
        if await session.get(KnowledgeChunk, knowledge_id) is None:
            raise HTTPException(status_code=404, detail="未找到这条知识。")
        raise HTTPException(status_code=409, detail="仅建库失败的知识可以重试。")
    await session.commit()
    return KnowledgeRecord.model_validate(record)


@router.get("", response_model=KnowledgePage)
async def list_knowledge(
    session: DatabaseSession,
    status: KnowledgeStatus | None = None,
    page: Annotated[int, Query(ge=1, le=2_147_483_647)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> KnowledgePage:
    # Keep the count and page on the same snapshot during concurrent inserts and updates.
    await session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
    rows = select(KnowledgeChunk)
    count = select(func.count()).select_from(KnowledgeChunk)
    if status is not None:
        rows = rows.where(KnowledgeChunk.status == status)
        count = count.where(KnowledgeChunk.status == status)
    total = (await session.execute(count)).scalar_one()
    records = await session.scalars(
        rows.order_by(KnowledgeChunk.id.desc()).offset((page - 1) * page_size).limit(page_size)
    )
    return KnowledgePage(
        page=page,
        page_size=page_size,
        total=total,
        items=[KnowledgeRecord.model_validate(record) for record in records],
    )
