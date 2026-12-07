from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from rag_service.integrations.milvus import MilvusIndex
from rag_service.integrations.siliconflow import SiliconFlow
from rag_service.knowledge import router as knowledge_router
from rag_service.retrieval import router as retrieval_router
from rag_service.settings import Settings


VALIDATION_MESSAGES = {
    "missing": "请填写此项",
    "string_too_short": "请输入非空白文本",
    "too_short": "请至少填写一项",
    "string_type": "请输入文本",
    "list_type": "请输入列表",
    "json_invalid": "请求内容不是有效的 JSON",
}


async def invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
    detail = [
        {
            "loc": item["loc"],
            "type": item["type"],
            "msg": VALIDATION_MESSAGES.get(item["type"], item["msg"]),
        }
        for item in error.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": detail})


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        config = settings if settings is not None else Settings()
        engine = create_async_engine(config.database_url, pool_pre_ping=True)
        index = MilvusIndex(config)
        try:
            async with engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
            application.state.settings = config
            application.state.sessions = async_sessionmaker(engine, expire_on_commit=False)
            application.state.index = index
            async with httpx.AsyncClient() as http:
                application.state.models = SiliconFlow(http, config)
                yield
        finally:
            try:
                await index.close()
            finally:
                await engine.dispose()

    application = FastAPI(title="RAG 知识库", lifespan=lifespan)
    application.add_exception_handler(RequestValidationError, invalid_request)
    application.include_router(knowledge_router)
    application.include_router(retrieval_router)
    return application
