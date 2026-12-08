import json
from hashlib import sha256
from io import BytesIO
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.dialects.postgresql import insert

from rag_service.db.models import KnowledgeChunk, KnowledgeImport
from rag_service.dependencies import AppSettings, DatabaseSession
from rag_service.knowledge import KnowledgeCreate, validate_knowledge_text
from rag_service.settings import Settings
from rag_service.validation import public_validation_errors

router = APIRouter(prefix="/api/v1/knowledge/import", tags=["knowledge"])
PREVIEW_MAX_MIB = 2
IMPORT_MAX_MIB = 16
IMPORT_MAX_ROWS = 1_000


class DraftKnowledge(BaseModel):
    category: str = ""
    questions: list[str] = Field(default_factory=lambda: [""])
    answer: str = ""


class ImportErrorDetail(BaseModel):
    loc: list[str | int]
    msg: str


class ImportRow(BaseModel):
    line: int
    knowledge: DraftKnowledge = Field(default_factory=DraftKnowledge)
    errors: list[ImportErrorDetail] = Field(default_factory=list)


class ImportPreview(BaseModel):
    import_id: UUID
    rows: list[ImportRow]


class ImportResult(BaseModel):
    imported_count: int


async def read_upload(request: Request, max_mib: int) -> bytearray:
    body = bytearray()
    max_bytes = max_mib * 1024 * 1024
    async for chunk in request.stream():
        if len(body) + len(chunk) > max_bytes:
            raise HTTPException(413, f"文件或提交内容不能超过 {max_mib} MiB。")
        body.extend(chunk)
    return body


def reject_non_json_number(_value: str) -> None:
    raise ValueError("Invalid JSON number")


def editable_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return value.encode("utf-8", errors="replace").decode("utf-8").replace("\0", "")


def editable_knowledge(value: dict) -> DraftKnowledge:
    questions = value.get("questions")
    return DraftKnowledge(
        category=editable_text(value.get("category")),
        questions=([editable_text(question) for question in questions] or [""])
        if isinstance(questions, list) else [editable_text(questions)],
        answer=editable_text(value.get("answer")),
    )


def parse_row(line: int, raw: bytes, settings: Settings) -> ImportRow:
    try:
        decoded = raw.decode("utf-8")
        value = json.loads(decoded, parse_constant=reject_non_json_number)
    except UnicodeDecodeError:
        return ImportRow(line=line, errors=[ImportErrorDetail(loc=["body"], msg="此行包含无效的 UTF-8 字节。")])
    except (ValueError, RecursionError):
        return ImportRow(line=line, errors=[ImportErrorDetail(loc=["body"], msg="此行不是有效的 JSON。")])

    if not isinstance(value, dict):
        return ImportRow(line=line, errors=[ImportErrorDetail(loc=["body"], msg="每行必须是一个标准问答对象。")])
    try:
        knowledge = KnowledgeCreate.model_validate(value)
        validate_knowledge_text(knowledge, settings)
    except ValidationError as error:
        details = public_validation_errors(error.errors(include_input=False), prefix=("body",))
    except HTTPException as error:
        details = error.detail
    else:
        return ImportRow(line=line, knowledge=DraftKnowledge(**knowledge.model_dump()))
    return ImportRow(line=line, knowledge=editable_knowledge(value), errors=details)


def parse_import(body: bytearray, settings: Settings) -> list[ImportRow]:
    rows = []
    for line, raw in enumerate(BytesIO(body), 1):
        if line == 1:
            raw = raw.removeprefix(b"\xef\xbb\xbf")
        if not raw.strip(b" \t\r\n"):
            continue
        if len(rows) >= IMPORT_MAX_ROWS:
            raise HTTPException(413, f"每次最多录入 {IMPORT_MAX_ROWS} 条知识。")
        rows.append(parse_row(line, raw, settings))
    if not rows:
        raise HTTPException(422, "请提供至少一条标准问答。")
    return rows


@router.post("/preview")
async def preview_import(request: Request, settings: AppSettings) -> ImportPreview:
    body = await read_upload(request, PREVIEW_MAX_MIB)
    return ImportPreview(import_id=uuid4(), rows=parse_import(body, settings))


@router.post("/validate")
async def validate_draft(knowledge: KnowledgeCreate, settings: AppSettings) -> KnowledgeCreate:
    validate_knowledge_text(knowledge, settings)
    return knowledge


@router.post("", status_code=201)
async def import_knowledge(
    request: Request,
    import_id: Annotated[UUID, Header(alias="Idempotency-Key")],
    session: DatabaseSession,
    settings: AppSettings,
) -> ImportResult:
    body = await read_upload(request, IMPORT_MAX_MIB)
    content_hash = sha256(body).hexdigest()
    async with session.begin():
        # A retry waits for a concurrent request to commit or roll back the same import.
        receipt = await session.scalar(
            insert(KnowledgeImport)
            .values(id=import_id, content_hash=content_hash, imported_count=0)
            .on_conflict_do_nothing(index_elements=[KnowledgeImport.id])
            .returning(KnowledgeImport)
        )
        if receipt is None:
            receipt = await session.get_one(KnowledgeImport, import_id)
            if receipt.content_hash != content_hash:
                raise HTTPException(409, "此导入请求已完成，提交内容已发生变化。")
            return ImportResult(imported_count=receipt.imported_count)

        rows = parse_import(body, settings)
        errors = [
            {"line": row.line, "errors": [error.model_dump() for error in row.errors]}
            for row in rows if row.errors
        ]
        if errors:
            raise HTTPException(422, errors)

        session.add_all(KnowledgeChunk(**row.knowledge.model_dump()) for row in rows)
        receipt.imported_count = len(rows)
    return ImportResult(imported_count=len(rows))
