from datetime import timedelta
from uuid import UUID, uuid4

from sqlalchemy import and_, case, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag_service.db.models import KnowledgeChunk, KnowledgeStatus


async def claim(
    sessions: async_sessionmaker[AsyncSession], lease_seconds: float, max_attempts: int
) -> KnowledgeChunk | None:
    now = func.statement_timestamp()
    due = or_(
        and_(
            KnowledgeChunk.status == KnowledgeStatus.PENDING,
            or_(KnowledgeChunk.next_retry_at.is_(None), KnowledgeChunk.next_retry_at <= now),
        ),
        and_(
            KnowledgeChunk.status == KnowledgeStatus.PROCESSING,
            KnowledgeChunk.lease_expires_at <= now,
        ),
    )
    exhausted = (
        select(KnowledgeChunk.id)
        .where(due, KnowledgeChunk.attempt_count >= max_attempts)
        .with_for_update(skip_locked=True)
    )
    ready = (
        select(KnowledgeChunk.id)
        .where(due, KnowledgeChunk.attempt_count < max_attempts)
        .order_by(KnowledgeChunk.id)
        .limit(1)
        .with_for_update(skip_locked=True)
        .scalar_subquery()
    )
    async with sessions.begin() as session:
        await session.execute(
            update(KnowledgeChunk)
            .where(KnowledgeChunk.id.in_(exhausted))
            .values(
                status=KnowledgeStatus.FAILED,
                last_error=case(
                    (KnowledgeChunk.status == KnowledgeStatus.PROCESSING, "建库任务租约已到期，已耗尽尝试次数。"),
                    else_=func.coalesce(KnowledgeChunk.last_error, "建库任务已耗尽尝试次数。"),
                ),
                claim_token=None,
                lease_expires_at=None,
                next_retry_at=None,
                updated_at=now,
            )
        )
        # Hold the selected row lock until its new token and lease are committed.
        return await session.scalar(
            update(KnowledgeChunk)
            .where(KnowledgeChunk.id == ready)
            .values(
                status=KnowledgeStatus.PROCESSING,
                attempt_count=KnowledgeChunk.attempt_count + 1,
                claim_token=uuid4(),
                lease_expires_at=now + timedelta(seconds=lease_seconds),
                next_retry_at=None,
                updated_at=now,
            )
            .returning(KnowledgeChunk)
        )


async def finish(
    sessions: async_sessionmaker[AsyncSession],
    knowledge_id: int,
    claim_token: UUID,
    *,
    error: str | None = None,
    retry_delay: timedelta | None = None,
) -> bool:
    now = func.statement_timestamp()
    if retry_delay is not None:
        status = KnowledgeStatus.PENDING
    elif error is not None:
        status = KnowledgeStatus.FAILED
    else:
        status = KnowledgeStatus.INDEXED

    async with sessions.begin() as session:
        completed = await session.scalar(
            update(KnowledgeChunk)
            .where(
                KnowledgeChunk.id == knowledge_id,
                KnowledgeChunk.status == KnowledgeStatus.PROCESSING,
                KnowledgeChunk.claim_token == claim_token,
                KnowledgeChunk.lease_expires_at > now,
            )
            .values(
                status=status,
                indexed_at=now if status == KnowledgeStatus.INDEXED else None,
                last_error=error,
                next_retry_at=now + retry_delay if retry_delay is not None else None,
                claim_token=None,
                lease_expires_at=None,
                updated_at=now,
            )
            .returning(KnowledgeChunk.id)
        )
    return completed is not None
