import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import NamedTuple

import httpx
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from rag_service.db.evaluation import EvaluationRun
from rag_service.db.models import KnowledgeChunk, KnowledgeImport
from rag_service.integrations.errors import UpstreamError
from rag_service.integrations.milvus import MilvusIndex
from rag_service.integrations.siliconflow import SiliconFlow
from rag_service.settings import Settings


class Backend(NamedTuple):
    sessions: async_sessionmaker[AsyncSession]
    index: MilvusIndex
    models: SiliconFlow


@asynccontextmanager
async def connect_backend(settings: Settings) -> AsyncIterator[Backend]:
    if settings.siliconflow_api_key is None or not settings.siliconflow_api_key.get_secret_value().strip():
        raise RuntimeError("请配置 SILICONFLOW_API_KEY。")

    async with AsyncExitStack() as resources:
        engine = create_async_engine(settings.database_url, pool_pre_ping=True)
        resources.push_async_callback(engine.dispose)
        try:
            async with asyncio.timeout(settings.upstream_timeout_seconds), engine.connect() as connection:
                await connection.execute(select(KnowledgeChunk).limit(0))
                await connection.execute(select(KnowledgeImport).limit(0))
                if settings.evaluation_enabled:
                    await connection.execute(select(EvaluationRun).limit(0))
        except (SQLAlchemyError, OSError):
            raise RuntimeError("无法访问 PostgreSQL 业务表，请检查连接配置并执行 Alembic 迁移。") from None

        index = MilvusIndex(settings)
        resources.push_async_callback(index.close)
        await index.check_connection()

        http = await resources.enter_async_context(httpx.AsyncClient())
        models = SiliconFlow(http, settings)
        try:
            await models.check_connection()
        except UpstreamError as error:
            raise RuntimeError(str(error)) from None
        yield Backend(async_sessionmaker(engine, expire_on_commit=False), index, models)
