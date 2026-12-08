import asyncio
import logging
from datetime import timedelta

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag_service.backend import connect_backend
from rag_service.evaluation_queue import claim_evaluation, finish_evaluation
from rag_service.evaluation_retrieval import EvaluationAttempt, evaluate_retrieval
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


async def evaluate_one(
    sessions: async_sessionmaker[AsyncSession], models: SiliconFlow, index: MilvusIndex, settings: Settings
) -> bool:
    claim = await claim_evaluation(sessions, settings)
    if claim is None:
        return False

    try:
        attempt = await evaluate_retrieval(sessions, index, models, claim.case, claim.result.scheme, settings)
    except Exception:
        logger.exception(
            "Evaluation failed for run %s, case %s, scheme %s",
            claim.result.run_id, claim.case.case_id, claim.result.scheme,
        )
        attempt = EvaluationAttempt(error_stage="worker", error_summary="评测 Worker 遇到内部错误。")

    retry_delay = None
    if attempt.retryable and claim.result.attempt_count < settings.worker_max_attempts:
        retry_delay = timedelta(seconds=settings.worker_retry_delay_seconds)
    if not await finish_evaluation(
        sessions, claim, payload=attempt.payload, error_stage=attempt.error_stage,
        error_summary=attempt.error_summary, retry_delay=retry_delay,
    ):
        logger.warning("Evaluation lease lost for run %s, case %s", claim.result.run_id, claim.case.case_id)
    return True


async def run_worker(settings: Settings, *, once: bool = False) -> None:
    async with connect_backend(settings) as (sessions, index, models):
        while True:
            worked = False
            try:
                worked = await index_one(sessions, models, index, settings)
            except (SQLAlchemyError, OSError) as error:
                if once:
                    raise
                logger.warning("PostgreSQL indexing operation failed (%s)", type(error).__name__)
            if settings.evaluation_enabled:
                try:
                    worked = await evaluate_one(sessions, models, index, settings) or worked
                except (SQLAlchemyError, OSError) as error:
                    if once:
                        raise
                    logger.warning("PostgreSQL evaluation operation failed (%s)", type(error).__name__)
            if once:
                return
            if not worked:
                await asyncio.sleep(settings.worker_poll_seconds)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    try:
        asyncio.run(run_worker(Settings()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
