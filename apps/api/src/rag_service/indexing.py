from datetime import timedelta
from uuid import UUID, uuid4

from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag_service.db.models import KnowledgeChunk, KnowledgeStatus


async def claim(
    sessions: async_sessionmaker[AsyncSession], lease_seconds: float
) -> KnowledgeChunk | None:
    now = func.now()
    # Lock and update in one transaction so concurrent workers claim different records.
    ready = (
        select(KnowledgeChunk.id)
        .where(
            KnowledgeChunk.status == KnowledgeStatus.PENDING,
            or_(KnowledgeChunk.next_retry_at.is_(None), KnowledgeChunk.next_retry_at <= now),
        )
        .order_by(KnowledgeChunk.id)
        .limit(1)
        .with_for_update(skip_locked=True)
        .scalar_subquery()
    )
    async with sessions.begin() as session:
        return await session.scalar(
            update(KnowledgeChunk)
            .where(KnowledgeChunk.id == ready, KnowledgeChunk.status == KnowledgeStatus.PENDING)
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
    error: str | None = None,
) -> bool:
    now = func.now()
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
                status=KnowledgeStatus.INDEXED if error is None else KnowledgeStatus.FAILED,
                indexed_at=now if error is None else None,
                last_error=error,
                claim_token=None,
                lease_expires_at=None,
                updated_at=now,
            )
            .returning(KnowledgeChunk.id)
        )
    return completed is not None
