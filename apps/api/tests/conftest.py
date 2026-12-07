import asyncio
import json
import os
from collections import deque
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from uuid import uuid4

import asyncpg
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pymilvus import MilvusClient
from pydantic_settings import SettingsConfigDict
from sqlalchemy.engine import make_url

from rag_service.integrations.milvus import connection_options, initialize_collection
from rag_service.settings import Settings


class IsolatedSettings(Settings):
    model_config = SettingsConfigDict(env_file=None)

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings):
        return (init_settings,)


@pytest.fixture(scope="module")
def test_database_url():
    configured_url = os.environ.get("RAG_TEST_DATABASE_URL")
    if not configured_url:
        pytest.skip("RAG_TEST_DATABASE_URL is required for PostgreSQL integration tests")

    admin_url = make_url(configured_url)
    database = f"rag_test_{uuid4().hex}"
    admin_dsn = admin_url.set(drivername="postgresql").render_as_string(hide_password=False)

    async def execute(sql):
        connection = await asyncpg.connect(admin_dsn)
        try:
            await connection.execute(sql)
        finally:
            await connection.close()

    asyncio.run(execute(f'CREATE DATABASE "{database}"'))
    try:
        url = admin_url.set(database=database).render_as_string(hide_password=False)
        config = Config(Path(__file__).resolve().parents[1] / "alembic.ini")
        config.attributes["database_url"] = url
        command.upgrade(config, "head")
        yield url
    finally:
        asyncio.run(execute(f'DROP DATABASE "{database}" WITH (FORCE)'))


@pytest.fixture
def model_server():
    responses = deque()

    class Embeddings(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/v1/models" and self.headers.get("Authorization") == "Bearer rag-test":
                self.send_response(200)
                self.end_headers()
            else:
                self.send_error(401)

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/embeddings":
                response = responses.popleft() if responses else (200, {"data": [{"embedding": [1.0] * 1024}]})
            elif self.path == "/v1/rerank":
                if request["query"] == "精排服务故障":
                    response = (503, {"error": "test: rerank unavailable"})
                else:
                    results = [{"index": index, "relevance_score": -0.25} for index in range(request["top_n"])]
                    response = (200, {"results": results})
            else:
                self.send_error(404)
                return
            status, payload, *gates = response
            if gates:
                assert gates[0].wait(timeout=10)
            body = json.dumps(payload).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Embeddings) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", responses
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture(scope="module")
def integration_settings(test_database_url):
    uri = os.environ.get("RAG_TEST_MILVUS_URI")
    if not uri:
        pytest.skip("RAG_TEST_MILVUS_URI is required for application startup")

    def configure(*, milvus_collection=None, **overrides):
        return IsolatedSettings(
            database_url=test_database_url,
            milvus_uri=uri,
            milvus_collection=milvus_collection or f"rag_test_{uuid4().hex}",
            **overrides,
        )

    return configure


@pytest.fixture(scope="module")
def ready_index(integration_settings):
    settings = integration_settings()
    with closing(MilvusClient(**connection_options(settings))) as milvus:
        try:
            initialize_collection(settings)
            yield settings
        finally:
            if milvus.has_collection(settings.milvus_collection, timeout=10):
                milvus.drop_collection(settings.milvus_collection, timeout=10)


@pytest.fixture
def backend_settings(ready_index, model_server, integration_settings):
    url, _ = model_server
    return integration_settings(
        milvus_collection=ready_index.milvus_collection,
        siliconflow_base_url=url,
        siliconflow_api_key="rag-test",
    )


@pytest.fixture
def knowledge_client(backend_settings):
    from rag_service.app import create_app

    with TestClient(create_app(backend_settings)) as client:
        yield client
