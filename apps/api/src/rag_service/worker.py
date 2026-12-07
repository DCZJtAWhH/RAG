import asyncio
import logging
from datetime import timedelta

import httpx
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from rag_service.indexing import claim, finish
from rag_service.integrations.errors import UpstreamError
from rag_service.integrations.milvus import MilvusIndex
from rag_service.integrations.siliconflow import SiliconFlow
from rag_service.knowledge_text import format_retrieval_text
from rag_service.settings import Settings

logger = logging.getLogger(__name__)


async def index_one(
    sessions: async_sessionmaker[AsyncSession],
    models: SiliconFlow,
    index: MilvusIndex,
    settings: Settings,
) -> bool:
    record = await claim(sessions, settings.worker_lease_seconds, settings.worker_max_attempts)
    if record is None:
        return False
    assert record.claim_token is not None

    failure = None
    try:
        async with asyncio.timeout(settings.worker_attempt_timeout_seconds):
            text = format_retrieval_text(record.questions, record.answer)
            vector = await models.embed(text)
            await index.upsert(record.id, record.category, text, vector)
    except UpstreamError as error:
        failure = error
    except TimeoutError:
        failure = UpstreamError("建库调用超时。", retryable=True)

    retry_delay = None
    if failure and failure.retryable and record.attempt_count < settings.worker_max_attempts:
        retry_delay = timedelta(seconds=settings.worker_retry_delay_seconds)

    if not await finish(
        sessions, record.id, record.claim_token, error=str(failure) if failure else None, retry_delay=retry_delay
    ):
        logger.warning("Lease lost while indexing knowledge %s", record.id)
    elif failure:
        logger.warning("Indexing attempt %s for knowledge %s failed: %s", record.attempt_count, record.id, failure)
    return True


async def run_worker(settings: Settings, *, once: bool = False) -> None:
    if settings.siliconflow_api_key is None or not settings.siliconflow_api_key.get_secret_value().strip():
        raise ValueError("SILICONFLOW_API_KEY is required to run the Worker")
    engine = create_async_engine(settings.database_url, pool_pre_ping=True)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    index = MilvusIndex(settings)
    try:
        async with httpx.AsyncClient() as http:
            models = SiliconFlow(http, settings)
            if once:
                await index_one(sessions, models, index, settings)
                return
            while True:
                try:
                    if await index_one(sessions, models, index, settings):
                        continue
                except SQLAlchemyError as error:
                    logger.warning("PostgreSQL indexing operation failed (%s)", type(error).__name__)
                await asyncio.sleep(settings.worker_poll_seconds)
    finally:
        try:
            await index.close()
        finally:
            await engine.dispose()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    try:
        asyncio.run(run_worker(Settings()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
