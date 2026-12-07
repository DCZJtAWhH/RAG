import asyncio
import os
from pathlib import Path
from uuid import uuid4

import asyncpg
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy.engine import make_url


@pytest.fixture(scope="session")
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
def knowledge_client(test_database_url):
    from rag_service.app import create_app
    from rag_service.settings import Settings

    settings = Settings(database_url=test_database_url)
    with TestClient(create_app(settings)) as client:
        yield client
