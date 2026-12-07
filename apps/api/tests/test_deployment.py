import asyncio
import os
import subprocess
import sys
from contextlib import closing

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from pymilvus import MilvusClient

from rag_service.app import create_app
from rag_service.integrations.milvus import connection_options
from rag_service.worker import run_worker


@pytest.fixture
def deployment_environment(integration_settings):
    settings = integration_settings(siliconflow_api_key="rag-test")
    with closing(MilvusClient(**connection_options(settings))) as milvus:
        try:
            yield settings, milvus
        finally:
            if milvus.has_collection(settings.milvus_collection, timeout=10):
                milvus.drop_collection(settings.milvus_collection, timeout=10)


def initialize(settings, cwd):
    platform_keys = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP")
    connection = connection_options(settings)
    env = {key: os.environ[key] for key in platform_keys if key in os.environ}
    env.update(
        PYTHONUTF8="1",
        DATABASE_URL=settings.database_url,
        MILVUS_URI=connection["uri"],
        MILVUS_DB_NAME=connection["db_name"],
        MILVUS_TOKEN=connection["token"],
        MILVUS_COLLECTION=settings.milvus_collection,
        KNOWLEDGE_CATEGORY_MAX_BYTES=str(settings.knowledge_category_max_bytes),
    )
    return subprocess.run(
        [sys.executable, "-m", "rag_service.init_milvus"],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )


def test_milvus_initialization_revalidates_existing_collection(deployment_environment, tmp_path):
    settings, milvus = deployment_environment
    collection = settings.milvus_collection
    first = initialize(settings, tmp_path)
    assert first.returncode == 0, first.stderr
    collection_id = milvus.describe_collection(collection, timeout=10)["collection_id"]

    second = initialize(settings, tmp_path)
    assert second.returncode == 0, second.stderr
    assert milvus.describe_collection(collection, timeout=10)["collection_id"] == collection_id

    incompatible = initialize(settings.model_copy(update={"knowledge_category_max_bytes": 257}), tmp_path)
    assert incompatible.returncode != 0
    assert "category" in incompatible.stderr
    assert milvus.describe_collection(collection, timeout=10)["collection_id"] == collection_id


def test_milvus_initialization_recovers_missing_index_and_rejects_wrong_metric(deployment_environment, tmp_path):
    settings, milvus = deployment_environment
    collection = settings.milvus_collection
    initial = initialize(settings, tmp_path)
    assert initial.returncode == 0, initial.stderr
    milvus.release_collection(collection, timeout=10)
    milvus.drop_index(collection, "dense", timeout=10)

    recovered = initialize(settings, tmp_path)
    assert recovered.returncode == 0, recovered.stderr
    assert milvus.describe_index(collection, "dense", timeout=10)["metric_type"] == "COSINE"

    milvus.release_collection(collection, timeout=10)
    milvus.drop_index(collection, "dense", timeout=10)
    wrong = MilvusClient.prepare_index_params()
    wrong.add_index("dense", index_type="AUTOINDEX", metric_type="L2")
    milvus.create_index(collection, wrong, timeout=10)
    rejected = initialize(settings, tmp_path)
    assert rejected.returncode != 0
    assert "dense" in rejected.stderr
    assert milvus.describe_index(collection, "dense", timeout=10)["metric_type"] == "L2"


def test_startup_requires_prepared_milvus_without_initializing_it(deployment_environment):
    settings, milvus = deployment_environment
    with pytest.raises(RuntimeError, match="Milvus"):
        with TestClient(create_app(settings)):
            pytest.fail("API started with an unprepared Milvus collection")
    with pytest.raises(RuntimeError, match="Milvus"):
        asyncio.run(run_worker(settings, once=True))
    assert not milvus.has_collection(settings.milvus_collection, timeout=10)


def test_startup_rejects_invalid_model_credentials(backend_settings):
    settings = backend_settings.model_copy(update={"siliconflow_api_key": SecretStr("incorrect-test-key")})
    with pytest.raises(RuntimeError, match="HTTP 401"):
        with TestClient(create_app(settings)):
            pytest.fail("API started with invalid model credentials")
    with pytest.raises(RuntimeError, match="HTTP 401"):
        asyncio.run(run_worker(settings, once=True))
