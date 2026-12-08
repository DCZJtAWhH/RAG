from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from rag_service.backend import connect_backend
from rag_service.evaluation_api import router as evaluation_router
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
    config = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        async with connect_backend(config) as backend:
            application.state.settings = config
            application.state.sessions = backend.sessions
            application.state.index = backend.index
            application.state.models = backend.models
            yield

    application = FastAPI(title="RAG 知识库", lifespan=lifespan)
    application.add_exception_handler(RequestValidationError, invalid_request)
    application.include_router(knowledge_router)
    application.include_router(retrieval_router)
    if config.evaluation_enabled:
        application.include_router(evaluation_router)
    return application
