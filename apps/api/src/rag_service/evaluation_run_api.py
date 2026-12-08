from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_service.db.evaluation import (
    ACTIVE_RESULT,
    EvaluationCase,
    EvaluationDataset,
    EvaluationResult,
    EvaluationRun,
    EvaluationVersion,
    ResultStatus,
)
from rag_service.db.models import KnowledgeChunk
from rag_service.dependencies import AppSettings, DatabaseSession
from rag_service.evaluation_reports import DiagnosticReason, case_report, scheme_report
from rag_service.evaluation_retrieval import BM25_TOP_K, DENSE_TOP_K, FINAL_TOP_K, FUSION_TOP_K, SCHEMES
from rag_service.integrations.siliconflow import EMBEDDING_MODEL, RERANK_MODEL
from rag_service.settings import Settings

router = APIRouter()


class RunInput(BaseModel):
    version_id: int


@cache
def installed_code_version() -> str:
    package = Path(__file__).resolve().parent
    digest = sha256()
    for source in sorted(package.rglob("*.py")):
        digest.update(source.relative_to(package).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(source.read_bytes())
        digest.update(b"\0")
    return f"sha256:{digest.hexdigest()}"


def configuration(settings: Settings) -> dict:
    return {
        "models": {"bm25": "Milvus BM25", "embedding": EMBEDDING_MODEL, "rerank": RERANK_MODEL},
        "top_k": {"bm25": BM25_TOP_K, "dense": DENSE_TOP_K, "fusion": FUSION_TOP_K, "final": FINAL_TOP_K},
        "code_version": settings.evaluation_code_version or installed_code_version(),
    }


def run_payload(
    run: EvaluationRun, version: EvaluationVersion, dataset: EvaluationDataset,
    *, total: int, completed: int, failed: int,
) -> dict:
    return {
        "id": run.id, "dataset_id": dataset.id, "dataset_name": dataset.name, "version": version.number,
        "version_id": version.id, "schemes": run.schemes, "status": run.status,
        "total_cases": total, "completed_cases": completed, "failed_cases": failed,
        "configuration": run.configuration, "error": run.error,
        "created_at": run.created_at, "finished_at": run.finished_at,
    }


async def annotation_problems(session: AsyncSession, cases: list[EvaluationCase]) -> list[dict]:
    ids = {knowledge_id for case in cases for knowledge_id in case.expected_knowledge_ids}
    categories = dict((await session.execute(
        select(KnowledgeChunk.id, KnowledgeChunk.category).where(KnowledgeChunk.id.in_(ids))
    )).all()) if ids else {}
    issues = []
    for case in cases:
        for knowledge_id in case.expected_knowledge_ids:
            if knowledge_id not in categories:
                reason = "missing"
            elif case.category is not None and categories[knowledge_id] != case.category:
                reason = "category_mismatch"
            else:
                continue
            issues.append({"case_id": case.case_id, "knowledge_id": knowledge_id, "reason": reason})
    return issues


@router.post("/runs", status_code=201)
async def create_run(body: RunInput, session: DatabaseSession, settings: AppSettings):
    async with session.begin():
        row = (await session.execute(
            select(EvaluationVersion, EvaluationDataset)
            .join(EvaluationDataset, EvaluationDataset.id == EvaluationVersion.dataset_id)
            .where(EvaluationVersion.id == body.version_id)
        )).one_or_none()
        if row is None:
            raise HTTPException(404, detail="题集版本不存在。")
        version, dataset = row
        cases = list(await session.scalars(
            select(EvaluationCase).where(EvaluationCase.version_id == version.id).order_by(EvaluationCase.position)
        ))
        if issues := await annotation_problems(session, cases):
            raise HTTPException(422, detail=issues)

        run = EvaluationRun(version_id=version.id, schemes=list(SCHEMES), configuration=configuration(settings))
        session.add(run)
        await session.flush()
        session.add_all(
            EvaluationResult(run_id=run.id, case_id=case.case_id, scheme=scheme)
            for case in cases for scheme in run.schemes
        )
        return run_payload(run, version, dataset, total=len(cases), completed=0, failed=0)


def runs_with_progress():
    per_case = (
        select(
            EvaluationResult.run_id,
            (func.count().filter(EvaluationResult.status.in_(ACTIVE_RESULT)) == 0).label("completed"),
            (func.count().filter(EvaluationResult.status == ResultStatus.FAILED) > 0).label("failed"),
        )
        .group_by(EvaluationResult.run_id, EvaluationResult.case_id)
        .subquery()
    )
    counts = (
        select(
            per_case.c.run_id,
            func.count().label("total"),
            func.count().filter(per_case.c.completed).label("completed"),
            func.count().filter(per_case.c.failed).label("failed"),
        )
        .group_by(per_case.c.run_id).subquery()
    )
    return (
        select(
            EvaluationRun, EvaluationVersion, EvaluationDataset,
            func.coalesce(counts.c.total, 0), func.coalesce(counts.c.completed, 0), func.coalesce(counts.c.failed, 0),
        )
        .join(EvaluationVersion, EvaluationVersion.id == EvaluationRun.version_id)
        .join(EvaluationDataset, EvaluationDataset.id == EvaluationVersion.dataset_id)
        .outerjoin(counts, counts.c.run_id == EvaluationRun.id)
    )


@router.get("/runs")
async def list_runs(session: DatabaseSession, version_id: int | None = None):
    statement = runs_with_progress().order_by(EvaluationRun.id.desc())
    if version_id is not None:
        statement = statement.where(EvaluationRun.version_id == version_id)
    return [
        run_payload(run, version, dataset, total=total, completed=completed, failed=failed)
        for run, version, dataset, total, completed, failed in await session.execute(statement)
    ]


@router.get("/runs/{run_id}")
async def get_run(run_id: int, session: DatabaseSession):
    row = (await session.execute(runs_with_progress().where(EvaluationRun.id == run_id))).one_or_none()
    if row is None:
        raise HTTPException(404, detail="评测运行不存在。")
    run, version, dataset, total, completed, failed = row
    return run_payload(run, version, dataset, total=total, completed=completed, failed=failed)


async def get_run_results(
    session: AsyncSession, run_id: int
) -> tuple[EvaluationRun, list[tuple[EvaluationCase, EvaluationResult]]]:
    run = await session.get(EvaluationRun, run_id)
    if run is None:
        raise HTTPException(404, detail="评测运行不存在。")
    rows = await session.execute(
        select(EvaluationCase, EvaluationResult)
        .join(EvaluationResult, EvaluationResult.case_id == EvaluationCase.case_id)
        .where(EvaluationCase.version_id == run.version_id, EvaluationResult.run_id == run.id)
        .order_by(EvaluationCase.position, EvaluationResult.scheme)
    )
    return run, [(case, result) for case, result in rows]


@router.get("/runs/{run_id}/report")
async def get_run_report(run_id: int, session: DatabaseSession):
    run, results = await get_run_results(session, run_id)
    return {"schemes": {
        scheme: scheme_report(scheme, [(case, result) for case, result in results if result.scheme == scheme])
        for scheme in run.schemes
    }}


@router.get("/runs/{run_id}/cases")
async def get_run_cases(
    run_id: int, session: DatabaseSession, reason: Annotated[DiagnosticReason | None, Query(alias="filter")] = None
):
    _, results = await get_run_results(session, run_id)
    cases = case_report(results)
    if reason is None:
        return cases
    return [
        case for case in cases
        if any(event["reason"] == reason for result in case["results"].values() for event in result["diagnostics"])
    ]
