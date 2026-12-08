import json
from collections.abc import Iterable, Iterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_service.db.evaluation import EvaluationCase, EvaluationDataset, EvaluationVersion
from rag_service.dependencies import AppSettings, DatabaseSession
from rag_service.evaluation_ids import DatabaseID, DatabaseIDPath, VERSION_NUMBER_MAX, VersionNumberPath
from rag_service.evaluation_run_api import router as runs_router
from rag_service.knowledge_text import RequiredText, check_text
from rag_service.retrieval import validate_search_text
from rag_service.settings import BGE_M3_TEXT_MAX_BYTES, Settings

router = APIRouter(prefix="/api/v1/evaluation", tags=["evaluation"])
router.include_router(runs_router)


class CaseInput(BaseModel):
    model_config = ConfigDict(strict=True, from_attributes=True)
    case_id: str
    query: RequiredText
    category: RequiredText | None = None
    tags: list[str] = Field(default_factory=list)
    expected_knowledge_ids: list[DatabaseID]


class VersionInput(BaseModel):
    cases: list[Any]


def invalid_line(line: int, message: str) -> HTTPException:
    return HTTPException(422, detail={"line": line, "message": message})


def reject_non_json_number(value: str) -> None:
    raise ValueError(value)


def jsonl_rows(raw: bytes) -> Iterator[object]:
    for line, item in enumerate(raw.splitlines(), 1):
        try:
            decoded = item.decode("utf-8-sig" if line == 1 else "utf-8")
        except UnicodeDecodeError as error:
            raise invalid_line(line, "此行包含无效的 UTF-8 字节。") from error
        try:
            yield json.loads(decoded, parse_constant=reject_non_json_number)
        except (ValueError, RecursionError) as error:
            raise invalid_line(line, "此行不是有效的 JSON。") from error


def validate_cases(rows: Iterable[object], settings: Settings) -> list[CaseInput]:
    cases = []
    seen = set()
    for line, row in enumerate(rows, 1):
        try:
            case = CaseInput.model_validate(row)
        except ValidationError as error:
            issue = error.errors(include_input=False)[0]
            field = ".".join(map(str, issue["loc"])) or "题目"
            raise invalid_line(line, f"{field} 缺失或格式无效。") from error
        if not case.case_id.strip() or check_text(case.case_id, 2048):
            raise invalid_line(line, "case_id 须为非空的有效文本且不超过 2048 个 UTF-8 字节。")
        if case.case_id in seen:
            raise invalid_line(line, f"case_id 重复（{case.case_id}）。")
        if any(check_text(tag, 2**31 - 1) for tag in case.tags):
            raise invalid_line(line, "tags 包含无效文本。")
        if len(case.expected_knowledge_ids) != len(set(case.expected_knowledge_ids)):
            raise invalid_line(line, "expected_knowledge_ids 含重复知识 ID。")
        try:
            validate_search_text(case.query, "query", BGE_M3_TEXT_MAX_BYTES, normalize_for_model=True)
            if case.category is not None:
                validate_search_text(case.category, "category", settings.knowledge_category_max_bytes)
        except HTTPException as error:
            raise invalid_line(line, error.detail) from error
        seen.add(case.case_id)
        cases.append(case)
    if not cases:
        raise invalid_line(1, "请至少提供一道题。")
    return cases


def version_payload(dataset: EvaluationDataset, version: EvaluationVersion, cases: list[CaseInput]) -> dict:
    return {"id": version.id, "dataset_id": dataset.id, "dataset_name": dataset.name,
            "version": version.number, "created_at": version.created_at, "cases": cases}


async def store_version(
    session: AsyncSession, dataset: EvaluationDataset, number: int, cases: list[CaseInput]
) -> dict:
    version = EvaluationVersion(dataset_id=dataset.id, number=number)
    session.add(version)
    await session.flush()
    session.add_all(
        EvaluationCase(version_id=version.id, position=position, **case.model_dump())
        for position, case in enumerate(cases)
    )
    return version_payload(dataset, version, cases)


@router.get("/datasets")
async def list_datasets(session: DatabaseSession):
    rows = await session.execute(
        select(EvaluationDataset, EvaluationVersion)
        .join(EvaluationVersion, EvaluationVersion.dataset_id == EvaluationDataset.id)
        .order_by(desc(EvaluationDataset.id), desc(EvaluationVersion.number))
    )
    datasets = {}
    for dataset, version in rows:
        record = datasets.setdefault(dataset.id, {"id": dataset.id, "name": dataset.name, "versions": []})
        record["versions"].append({"id": version.id, "version": version.number, "created_at": version.created_at})
    return list(datasets.values())


@router.post("/datasets/import", status_code=201)
async def import_dataset(name: str, request: Request, session: DatabaseSession, settings: AppSettings):
    name = name.strip()
    if not name or check_text(name, 256):
        raise HTTPException(422, detail="题集名称须为非空的有效文本且不超过 256 个 UTF-8 字节。")
    cases = validate_cases(jsonl_rows(await request.body()), settings)
    async with session.begin():
        dataset = EvaluationDataset(name=name)
        session.add(dataset)
        await session.flush()
        return await store_version(session, dataset, 1, cases)


@router.post("/datasets/{dataset_id}/versions", status_code=201)
async def save_version(dataset_id: DatabaseIDPath, body: VersionInput, session: DatabaseSession, settings: AppSettings):
    cases = validate_cases(body.cases, settings)
    async with session.begin():
        dataset = await session.scalar(
            select(EvaluationDataset).where(EvaluationDataset.id == dataset_id).with_for_update()
        )
        if dataset is None:
            raise HTTPException(404, detail="题集不存在。")
        latest = await session.scalar(
            select(EvaluationVersion.number)
            .where(EvaluationVersion.dataset_id == dataset_id)
            .order_by(desc(EvaluationVersion.number)).limit(1)
        )
        if latest == VERSION_NUMBER_MAX:
            raise HTTPException(409, detail="题集版本号已达到存储上限。")
        return await store_version(session, dataset, (latest or 0) + 1, cases)


@router.get("/datasets/{dataset_id}/versions/{number}")
async def get_version(dataset_id: DatabaseIDPath, number: VersionNumberPath, session: DatabaseSession):
    row = (await session.execute(
        select(EvaluationDataset, EvaluationVersion)
        .join(EvaluationVersion, EvaluationVersion.dataset_id == EvaluationDataset.id)
        .where(EvaluationDataset.id == dataset_id, EvaluationVersion.number == number)
    )).one_or_none()
    if row is None:
        raise HTTPException(404, detail="题集版本不存在。")
    dataset, version = row
    records = await session.scalars(
        select(EvaluationCase).where(EvaluationCase.version_id == version.id).order_by(EvaluationCase.position)
    )
    return version_payload(dataset, version, [CaseInput.model_validate(record) for record in records])
