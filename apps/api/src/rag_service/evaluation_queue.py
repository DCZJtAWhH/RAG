from datetime import timedelta
from typing import NamedTuple
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag_service.db.evaluation import (
    ACTIVE_RESULT,
    ACTIVE_RUN,
    EvaluationCase,
    EvaluationResult,
    EvaluationRun,
    ResultStatus,
    RunStatus,
    version_results,
)
from rag_service.settings import Settings


class EvaluationClaim(NamedTuple):
    case: EvaluationCase
    result: EvaluationResult


async def lock_run_queue(session: AsyncSession) -> None:
    # Serialize run ID allocation with claims across Worker processes in this database.
    await session.execute(select(func.pg_advisory_xact_lock(0x524147, 0x4556414C)))


async def next_item(session: AsyncSession, run: EvaluationRun):
    return (await session.execute(
        version_results(run.version_id)
        .where(EvaluationResult.run_id == run.id, EvaluationResult.status.in_(ACTIVE_RESULT))
        .limit(1)
    )).one_or_none()


async def finalize_run(session: AsyncSession, run: EvaluationRun) -> None:
    states = set(await session.scalars(
        select(EvaluationResult.status).where(EvaluationResult.run_id == run.id).distinct()
    ))
    if states.intersection(ACTIVE_RESULT):
        return
    if not states:
        run.status = RunStatus.FAILED
        run.error = "运行缺少待评测题目和方案。"
    elif ResultStatus.FAILED in states:
        run.status = RunStatus.COMPLETED_WITH_FAILURES
    else:
        run.status = RunStatus.COMPLETED
    run.finished_at = await session.scalar(select(func.statement_timestamp()))


async def claim_evaluation(
    sessions: async_sessionmaker[AsyncSession], settings: Settings
) -> EvaluationClaim | None:
    async with sessions.begin() as session:
        await lock_run_queue(session)
        # Finish an active run first, even if an earlier ID became visible after it started.
        run = await session.scalar(
            select(EvaluationRun).where(EvaluationRun.status.in_(ACTIVE_RUN))
            .order_by((EvaluationRun.status == RunStatus.PROCESSING).desc(), EvaluationRun.id).limit(1).with_for_update()
        )
        if run is None:
            return None

        while row := await next_item(session, run):
            case, result = row
            now = await session.scalar(select(func.statement_timestamp()))
            due_at = (
                result.lease_expires_at if result.status == ResultStatus.PROCESSING else result.next_retry_at
            )
            if due_at is not None and due_at > now:
                return None
            if result.attempt_count >= settings.worker_max_attempts:
                if result.status == ResultStatus.PROCESSING:
                    result.error_stage = "worker"
                    result.error_summary = "评测任务租约已到期，已耗尽尝试次数。"
                result.status = ResultStatus.FAILED
                result.claim_token = result.lease_expires_at = result.next_retry_at = None
                continue

            run.status = RunStatus.PROCESSING
            result.status = ResultStatus.PROCESSING
            result.attempt_count += 1
            result.claim_token = uuid4()
            result.lease_expires_at = now + timedelta(seconds=settings.worker_lease_seconds)
            result.next_retry_at = None
            result.payload = result.error_stage = result.error_summary = None
            return EvaluationClaim(case, result)

        await finalize_run(session, run)
        return None


async def finish_evaluation(
    sessions: async_sessionmaker[AsyncSession],
    claim: EvaluationClaim,
    *,
    payload: dict | None = None,
    error_stage: str | None = None,
    error_summary: str | None = None,
    retry_delay: timedelta | None = None,
) -> bool:
    prior = claim.result
    async with sessions.begin() as session:
        run = await session.scalar(
            select(EvaluationRun).where(EvaluationRun.id == prior.run_id).with_for_update()
        )
        if run is None or run.status not in ACTIVE_RUN:
            return False
        now = await session.scalar(select(func.statement_timestamp()))
        result = await session.scalar(
            select(EvaluationResult).where(
                EvaluationResult.run_id == prior.run_id,
                EvaluationResult.case_id == prior.case_id,
                EvaluationResult.scheme == prior.scheme,
                EvaluationResult.status == ResultStatus.PROCESSING,
                EvaluationResult.claim_token == prior.claim_token,
                EvaluationResult.lease_expires_at > now,
            )
        )
        if result is None:
            return False
        result.claim_token = result.lease_expires_at = None
        result.payload = payload
        result.error_stage = error_stage
        result.error_summary = error_summary
        if retry_delay is not None:
            result.status = ResultStatus.PENDING
            result.next_retry_at = now + retry_delay
        else:
            result.status = ResultStatus.FAILED if error_stage is not None else ResultStatus.SUCCEEDED
            await finalize_run(session, run)
        return True
