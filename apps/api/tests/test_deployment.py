import asyncio
import os
import subprocess
import sys
from contextlib import closing
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pymilvus import MilvusClient

from rag_service.app import create_app
from rag_service.settings import Settings
from rag_service.worker import run_worker


@pytest.fixture
def deployment_environment(test_database_url):
    uri = os.environ.get("RAG_TEST_MILVUS_URI")
    if not uri:
        pytest.skip("RAG_TEST_MILVUS_URI is required for deployment tests")
    collection = f"rag_test_{uuid4().hex}"
    config = {
        "DATABASE_URL": test_database_url,
        "MILVUS_URI": uri,
        "MILVUS_DB_NAME": "default",
        "MILVUS_TOKEN": "",
        "MILVUS_COLLECTION": collection,
        "KNOWLEDGE_CATEGORY_MAX_BYTES": "256",
    }
    with closing(MilvusClient(uri=uri)) as milvus:
        try:
            yield config, milvus
        finally:
            if milvus.has_collection(collection, timeout=10):
                milvus.drop_collection(collection, timeout=10)


def initialize(config):
    return subprocess.run(
        [sys.executable, "-m", "rag_service.init_milvus"],
        env={**os.environ, **config},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )


def test_milvus_initialization_revalidates_existing_collection(deployment_environment):
    config, milvus = deployment_environment
    collection = config["MILVUS_COLLECTION"]
    first = initialize(config)
    assert first.returncode == 0, first.stderr
    collection_id = milvus.describe_collection(collection, timeout=10)["collection_id"]

    second = initialize(config)
    assert second.returncode == 0, second.stderr
    assert milvus.describe_collection(collection, timeout=10)["collection_id"] == collection_id

    incompatible = initialize({**config, "KNOWLEDGE_CATEGORY_MAX_BYTES": "257"})
    assert incompatible.returncode != 0
    assert "category" in incompatible.stderr
    assert milvus.describe_collection(collection, timeout=10)["collection_id"] == collection_id


def test_milvus_initialization_recovers_missing_index_and_rejects_wrong_metric(deployment_environment):
    config, milvus = deployment_environment
    collection = config["MILVUS_COLLECTION"]
    initial = initialize(config)
    assert initial.returncode == 0, initial.stderr
    milvus.release_collection(collection, timeout=10)
    milvus.drop_index(collection, "dense", timeout=10)

    recovered = initialize(config)
    assert recovered.returncode == 0, recovered.stderr
    assert milvus.describe_index(collection, "dense", timeout=10)["metric_type"] == "COSINE"

    milvus.release_collection(collection, timeout=10)
    milvus.drop_index(collection, "dense", timeout=10)
    wrong = MilvusClient.prepare_index_params()
    wrong.add_index("dense", index_type="AUTOINDEX", metric_type="L2")
    milvus.create_index(collection, wrong, timeout=10)
    rejected = initialize(config)
    assert rejected.returncode != 0
    assert "dense" in rejected.stderr
    assert milvus.describe_index(collection, "dense", timeout=10)["metric_type"] == "L2"


def test_startup_requires_prepared_milvus_without_initializing_it(deployment_environment):
    config, milvus = deployment_environment
    collection = config["MILVUS_COLLECTION"]
    settings = Settings(
        database_url=config["DATABASE_URL"],
        milvus_uri=config["MILVUS_URI"],
        milvus_collection=collection,
        siliconflow_api_key="rag-test",
    )
    with pytest.raises(RuntimeError, match="Milvus"):
        with TestClient(create_app(settings)):
            pytest.fail("API started with an unprepared Milvus collection")
    with pytest.raises(RuntimeError, match="Milvus"):
        asyncio.run(run_worker(settings, once=True))
    assert not milvus.has_collection(collection, timeout=10)


def test_startup_rejects_invalid_model_credentials(backend_settings):
    settings = Settings(
        database_url=backend_settings.database_url,
        milvus_uri=backend_settings.milvus_uri,
        milvus_collection=backend_settings.milvus_collection,
        siliconflow_base_url=backend_settings.siliconflow_base_url,
        siliconflow_api_key="incorrect-test-key",
    )
    with pytest.raises(RuntimeError, match="HTTP 401"):
        with TestClient(create_app(settings)):
            pytest.fail("API started with invalid model credentials")
    with pytest.raises(RuntimeError, match="HTTP 401"):
        asyncio.run(run_worker(settings, once=True))
