import asyncio
from contextlib import closing, suppress
from datetime import datetime, timedelta
from socket import socket
from threading import Event
from time import monotonic, sleep

import asyncpg
import grpc
import httpx
import pytest
from fastapi.testclient import TestClient
from pymilvus import AsyncMilvusClient, MilvusClient
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from rag_service.app import create_app
from rag_service.integrations.errors import UpstreamError
from rag_service.integrations.milvus import MilvusIndex, connection_options, initialize_collection
from rag_service.integrations.siliconflow import SiliconFlow
from rag_service.worker import index_one, run_worker


def save_knowledge(client):
    response = client.post(
        "/api/v1/knowledge",
        json={"category": "设备支持", "questions": ["如何开启键盘背光？"], "answer": "按 Fn 和空格键。"},
    )
    assert response.status_code == 201
    return response.json()["id"]


def listed_knowledge(client, knowledge_id):
    records = client.get("/api/v1/knowledge").json()["items"]
    return next(record for record in records if record["id"] == knowledge_id)


def wait_for_status(client, knowledge_id, expected_status):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        record = listed_knowledge(client, knowledge_id)
        if record["status"] == expected_status:
            return record
        sleep(0.02)
    pytest.fail(f"Knowledge {knowledge_id} did not reach {expected_status}")


async def execute_fixture_sql(database_url, statement, *parameters):
    dsn = make_url(database_url).set(drivername="postgresql").render_as_string(hide_password=False)
    connection = await asyncpg.connect(dsn)
    try:
        await connection.execute(statement, *parameters)
    finally:
        await connection.close()


@pytest.fixture
def refuse_postgres_reconnect(monkeypatch, test_database_url):
    connect = asyncpg.connect
    database_name = make_url(test_database_url).database
    offline = Event()
    refused = Event()
    # Keep an exclusive socket bound without listening, so only this test's
    # adapter sees an actual TCP refusal without interrupting PostgreSQL.
    with socket() as unavailable:
        unavailable.bind(("127.0.0.1", 0))

        async def connect_with_outage(*args, **kwargs):
            if offline.is_set() and kwargs.get("database") == database_name:
                try:
                    return await connect(host="127.0.0.1", port=unavailable.getsockname()[1], timeout=2)
                except OSError:
                    refused.set()
                    raise
            return await connect(*args, **kwargs)

        monkeypatch.setattr(asyncpg, "connect", connect_with_outage)
        yield offline, refused


async def disconnect_postgres_sessions(database_url):
    await execute_fixture_sql(database_url, """
        SELECT pg_terminate_backend(pid)
        FROM pg_stat_activity
        WHERE datname = current_database() AND pid <> pg_backend_pid()
    """)


def test_manual_retry_requeues_only_failed_knowledge_and_keeps_its_id(backend_settings, model_server):
    settings = backend_settings
    _, responses = model_server
    responses.append((400, {"error": "test: upstream request rejected"}))
    with TestClient(create_app(settings)) as client:
        knowledge_id = save_knowledge(client)
        retry = f"/api/v1/knowledge/{knowledge_id}/retry"
        assert client.post("/api/v1/knowledge/9223372036854775807/retry").status_code == 404
        assert client.post(retry).status_code == 409

        asyncio.run(run_worker(settings, once=True))
        failed = listed_knowledge(client, knowledge_id)
        assert failed["status"] == "failed"
        assert "HTTP 400" in failed["last_error"]
        assert failed["attempt_count"] == 1

        response = client.post(retry)
        assert response.status_code == 200
        pending = response.json()
        assert pending["id"] == knowledge_id
        assert pending["status"] == "pending"
        assert pending["attempt_count"] == 0
        assert pending["last_error"] is None
        assert pending["next_retry_at"]
        assert client.post(retry).status_code == 409
        assert listed_knowledge(client, knowledge_id) == pending

        # Clear the pending fixture before the next test.
        responses.append((400, {}))
        asyncio.run(run_worker(settings, once=True))
        assert listed_knowledge(client, knowledge_id)["attempt_count"] == 1


@pytest.mark.parametrize("http_status", [408, 429, 503])
def test_transient_failure_is_retried_at_its_due_time_then_exhausts_attempts(
    backend_settings, model_server, http_status
):
    _, responses = model_server
    settings = backend_settings.model_copy(update={"worker_max_attempts": 2, "worker_retry_delay_seconds": 60})
    responses.extend([(http_status, {}), (http_status, {})])
    with TestClient(create_app(settings)) as client:
        knowledge_id = save_knowledge(client)
        asyncio.run(run_worker(settings, once=True))
        pending = listed_knowledge(client, knowledge_id)
        assert pending["status"] == "pending"
        assert pending["attempt_count"] == 1
        assert f"HTTP {http_status}" in pending["last_error"]
        assert datetime.fromisoformat(pending["next_retry_at"]) - datetime.fromisoformat(
            pending["updated_at"]
        ) == timedelta(seconds=60)

        asyncio.run(run_worker(settings, once=True))
        assert listed_knowledge(client, knowledge_id) == pending

        asyncio.run(execute_fixture_sql(
            settings.database_url, "UPDATE knowledge_chunks SET next_retry_at = now() WHERE id = $1", knowledge_id
        ))
        asyncio.run(run_worker(settings, once=True))
        failed = listed_knowledge(client, knowledge_id)
        assert failed["status"] == "failed"
        assert failed["attempt_count"] == 2
        assert failed["next_retry_at"] is None
        assert f"HTTP {http_status}" in failed["last_error"]


@pytest.mark.parametrize("max_attempts", [1, 2])
def test_interrupted_worker_is_recovered_after_lease_or_fails_when_exhausted(
    backend_settings, model_server, max_attempts
):
    _, responses = model_server
    settings = backend_settings.model_copy(update={
        "worker_max_attempts": max_attempts, "worker_attempt_timeout_seconds": 1, "worker_lease_seconds": 1.5,
    })
    with TestClient(create_app(settings)) as client:
        knowledge_id = save_knowledge(client)
        unblock = Event()
        responses.append((400, {}, unblock))

        async def interrupt():
            task = asyncio.create_task(run_worker(settings, once=True))
            try:
                return await asyncio.to_thread(wait_for_status, client, knowledge_id, "processing")
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

        try:
            processing = asyncio.run(interrupt())
        finally:
            unblock.set()
        assert processing["attempt_count"] == 1
        assert listed_knowledge(client, knowledge_id) == processing

        sleep(settings.worker_lease_seconds)
        responses.clear()
        responses.append((400, {}))
        asyncio.run(run_worker(settings, once=True))
        failed = listed_knowledge(client, knowledge_id)
        assert failed["status"] == "failed"
        assert failed["attempt_count"] == max_attempts
        assert ("租约" if max_attempts == 1 else "HTTP 400") in failed["last_error"]


def test_invalid_embedding_is_terminal(backend_settings, model_server):
    settings = backend_settings
    _, responses = model_server
    responses.append((200, {"data": [{"embedding": [1.0]}]}))
    with TestClient(create_app(settings)) as client:
        knowledge_id = save_knowledge(client)
        asyncio.run(run_worker(settings, once=True))
        failed = listed_knowledge(client, knowledge_id)
        assert failed["status"] == "failed"
        assert failed["attempt_count"] == 1
        assert failed["next_retry_at"] is None
        assert "1024" in failed["last_error"]


class PausedIndex:
    """Pause the Milvus boundary to control the order of two concurrent claims."""

    def __init__(self):
        self.entered = asyncio.Event()
        self.resume = asyncio.Event()

    async def upsert(self, *_args):
        self.entered.set()
        await self.resume.wait()


def test_stale_worker_cannot_publish_indexed_for_new_claim(backend_settings):
    settings = backend_settings
    with TestClient(create_app(settings)) as client:
        knowledge_id = save_knowledge(client)

        async def supersede_claim():
            engine = create_async_engine(settings.database_url)
            sessions = async_sessionmaker(engine, expire_on_commit=False)
            old_index, new_index = PausedIndex(), PausedIndex()
            try:
                async with httpx.AsyncClient() as http, asyncio.timeout(15), asyncio.TaskGroup() as tasks:
                    models = SiliconFlow(http, settings)
                    old = tasks.create_task(index_one(sessions, models, old_index, settings))
                    await old_index.entered.wait()
                    await execute_fixture_sql(
                        settings.database_url,
                        "UPDATE knowledge_chunks SET lease_expires_at = now() WHERE id = $1",
                        knowledge_id,
                    )
                    new = tasks.create_task(index_one(sessions, models, new_index, settings))
                    await new_index.entered.wait()
                    old_index.resume.set()
                    assert await old
                    processing = await asyncio.to_thread(listed_knowledge, client, knowledge_id)
                    assert processing["status"] == "processing"
                    assert processing["attempt_count"] == 2
                    new_index.resume.set()
                    assert await new
            finally:
                await engine.dispose()

        asyncio.run(supersede_claim())
        indexed = listed_knowledge(client, knowledge_id)
        assert indexed["status"] == "indexed"
        assert indexed["attempt_count"] == 2


@pytest.fixture
def recovery_collection(integration_settings, model_server):
    model_url, _ = model_server
    settings = integration_settings(
        siliconflow_base_url=model_url,
        siliconflow_api_key="rag-test",
        worker_retry_delay_seconds=60,
    )
    with closing(MilvusClient(**connection_options(settings))) as milvus:
        try:
            initialize_collection(settings)
            yield settings, milvus
        finally:
            if milvus.has_collection(settings.milvus_collection, timeout=10):
                milvus.drop_collection(settings.milvus_collection, timeout=10)


def test_milvus_parameter_error_is_terminal(recovery_collection):
    settings, _ = recovery_collection

    async def write_invalid_parameter():
        index = MilvusIndex(settings)
        long_category = "a" * (settings.knowledge_category_max_bytes + 1)
        try:
            with pytest.raises(UpstreamError, match="Milvus 拒绝了索引写入参数") as failure:
                await index.upsert(1, long_category, "检索文本", [1.0] * 1024)
            assert failure.value.retryable is False
        finally:
            await index.close()

    asyncio.run(write_invalid_parameter())


def milvus_rpc_error(status):
    return grpc.aio.AioRpcError(status, grpc.aio.Metadata(), grpc.aio.Metadata(), details="private upstream details")


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (grpc.StatusCode.DEADLINE_EXCEEDED, "pending"),
        (grpc.StatusCode.RESOURCE_EXHAUSTED, "pending"),
        (grpc.StatusCode.INVALID_ARGUMENT, "failed"),
    ],
)
def test_worker_classifies_milvus_rpc_failure_and_recovers_transient_errors(
    recovery_collection, monkeypatch, status, expected
):
    settings, _ = recovery_collection

    async def refuse_write(*args, **kwargs):
        raise milvus_rpc_error(status)

    with TestClient(create_app(settings)) as client:
        knowledge_id = save_knowledge(client)
        with monkeypatch.context() as sdk:
            sdk.setattr(AsyncMilvusClient, "upsert", refuse_write)
            asyncio.run(run_worker(settings, once=True))
        record = listed_knowledge(client, knowledge_id)
        assert record["status"] == expected
        assert record["attempt_count"] == 1
        assert "Milvus" in record["last_error"]
        assert "private upstream details" not in record["last_error"]

        if expected == "pending":
            assert record["next_retry_at"]
            asyncio.run(execute_fixture_sql(
                settings.database_url, "UPDATE knowledge_chunks SET next_retry_at = now() WHERE id = $1", knowledge_id
            ))
            asyncio.run(run_worker(settings, once=True))
            assert listed_knowledge(client, knowledge_id)["status"] == "indexed"
        else:
            assert record["next_retry_at"] is None


def test_retrieval_reports_recall_stage_for_milvus_rpc_failure(knowledge_client, monkeypatch):
    async def refuse_search(*args, **kwargs):
        raise milvus_rpc_error(grpc.StatusCode.DEADLINE_EXCEEDED)

    monkeypatch.setattr(AsyncMilvusClient, "hybrid_search", refuse_search)
    response = knowledge_client.post("/api/v1/retrieval/search", json={"query": "怎么打开键盘灯"})
    assert response.status_code == 502
    assert response.json()["detail"]["stage"] == "recall"
    assert "private upstream details" not in response.text


def test_startup_reports_unavailable_milvus_for_rpc_failure(backend_settings, monkeypatch):
    async def refuse_connection(*args, **kwargs):
        raise milvus_rpc_error(grpc.StatusCode.PERMISSION_DENIED)

    monkeypatch.setattr(AsyncMilvusClient, "get_load_state", refuse_connection)
    with pytest.raises(RuntimeError, match="无法访问 Milvus"):
        with TestClient(create_app(backend_settings)):
            pytest.fail("API started with an inaccessible Milvus collection")


class UncertainWrite:
    """Forward the write to real Milvus, then lose its acknowledgement."""

    def __init__(self, index):
        self.index = index

    async def upsert(self, *args):
        await self.index.upsert(*args)
        raise TimeoutError


async def index_with_uncertain_write(settings):
    engine = create_async_engine(settings.database_url)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    index = MilvusIndex(settings)
    try:
        async with httpx.AsyncClient() as http:
            await index_one(sessions, SiliconFlow(http, settings), UncertainWrite(index), settings)
    finally:
        try:
            await index.close()
        finally:
            await engine.dispose()


@pytest.mark.parametrize("intermediate_status", ["pending", "processing", "failed"])
def test_hidden_partial_index_is_recovered_with_one_milvus_row(recovery_collection, intermediate_status):
    settings, milvus = recovery_collection
    if intermediate_status == "failed":
        settings = settings.model_copy(update={"worker_max_attempts": 1})
    with TestClient(create_app(settings)) as client:
        knowledge_id = save_knowledge(client)
        if intermediate_status == "processing":
            asyncio.run(execute_fixture_sql(settings.database_url, """
                CREATE FUNCTION reject_index_status() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN
                  IF NEW.status = 'indexed' THEN
                    RAISE EXCEPTION 'test fault: PostgreSQL did not save indexed';
                  END IF;
                  RETURN NEW;
                END;
                $$;
                CREATE TRIGGER reject_index_status BEFORE UPDATE ON knowledge_chunks
                FOR EACH ROW EXECUTE FUNCTION reject_index_status()
            """))
            try:
                with pytest.raises(SQLAlchemyError, match="test fault: PostgreSQL did not save indexed"):
                    asyncio.run(run_worker(settings, once=True))
            finally:
                asyncio.run(execute_fixture_sql(settings.database_url, """
                    DROP TRIGGER reject_index_status ON knowledge_chunks;
                    DROP FUNCTION reject_index_status();
                """))
        else:
            asyncio.run(index_with_uncertain_write(settings))

        assert listed_knowledge(client, knowledge_id)["status"] == intermediate_status

        def milvus_rows():
            return milvus.get(
                settings.milvus_collection, ids=[knowledge_id], output_fields=["id"], consistency_level="Strong", timeout=10
            )

        assert milvus_rows() == [{"id": knowledge_id}]
        query = {"query": "怎么打开键盘灯"}
        hidden = client.post("/api/v1/retrieval/search", json=query)
        assert hidden.status_code == 200
        assert hidden.json()["results"] == []

        if intermediate_status == "failed":
            assert client.post(f"/api/v1/knowledge/{knowledge_id}/retry").status_code == 200
        elif intermediate_status == "pending":
            asyncio.run(execute_fixture_sql(
                settings.database_url, "UPDATE knowledge_chunks SET next_retry_at = now() WHERE id = $1", knowledge_id
            ))
        else:
            asyncio.run(execute_fixture_sql(
                settings.database_url, "UPDATE knowledge_chunks SET lease_expires_at = now() WHERE id = $1", knowledge_id
            ))
        asyncio.run(run_worker(settings, once=True))
        recovered = listed_knowledge(client, knowledge_id)
        assert recovered["status"] == "indexed"
        assert recovered["indexed_at"]
        assert recovered["last_error"] is None
        assert milvus_rows() == [{"id": knowledge_id}]
        visible = client.post("/api/v1/retrieval/search", json=query)
        assert visible.status_code == 200
        assert [entry["knowledge_id"] for entry in visible.json()["results"]] == [knowledge_id]
        assert visible.json()["results"][0]["rerank_score"] == -0.25


def test_retrieval_reports_the_failed_stage_instead_of_empty_results(recovery_collection, model_server):
    settings, milvus = recovery_collection
    _, responses = model_server
    with TestClient(create_app(settings)) as client:
        knowledge_id = save_knowledge(client)
        asyncio.run(run_worker(settings, once=True))
        assert listed_knowledge(client, knowledge_id)["status"] == "indexed"

        responses.append((429, {"error": "test: embedding rate limited"}))
        embedding = client.post("/api/v1/retrieval/search", json={"query": "怎么打开键盘灯"})
        assert embedding.status_code == 502
        assert embedding.json()["detail"]["stage"] == "embedding"

        rerank = client.post("/api/v1/retrieval/search", json={"query": "精排服务故障"})
        assert rerank.status_code == 502
        assert rerank.json()["detail"]["stage"] == "rerank"

        asyncio.run(execute_fixture_sql(settings.database_url, "ALTER TABLE knowledge_chunks RENAME TO unavailable"))
        try:
            postgres = client.post("/api/v1/retrieval/search", json={"query": "怎么打开键盘灯"})
            assert postgres.status_code == 503
            assert postgres.json()["detail"]["stage"] == "postgres"
        finally:
            asyncio.run(execute_fixture_sql(settings.database_url, "ALTER TABLE unavailable RENAME TO knowledge_chunks"))

        milvus.drop_collection(settings.milvus_collection, timeout=10)
        recall = client.post("/api/v1/retrieval/search", json={"query": "怎么打开键盘灯"})
        assert recall.status_code == 502
        assert recall.json()["detail"]["stage"] == "recall"


def test_retrieval_reports_postgres_stage_during_reconnect_failure(recovery_collection, refuse_postgres_reconnect):
    settings, _ = recovery_collection
    offline, refused = refuse_postgres_reconnect
    with TestClient(create_app(settings)) as client:
        knowledge_id = save_knowledge(client)
        asyncio.run(run_worker(settings, once=True))
        query = {"query": "怎么打开键盘灯"}
        asyncio.run(disconnect_postgres_sessions(settings.database_url))
        offline.set()
        try:
            unavailable = client.post("/api/v1/retrieval/search", json=query)
            assert refused.is_set()
            assert unavailable.status_code == 503
            assert unavailable.json()["detail"]["stage"] == "postgres"
        finally:
            offline.clear()

        recovered = client.post("/api/v1/retrieval/search", json=query)
        assert recovered.status_code == 200
        assert [item["knowledge_id"] for item in recovered.json()["results"]] == [knowledge_id]


def test_polling_worker_recovers_after_postgres_disconnect(
    recovery_collection, model_server, refuse_postgres_reconnect
):
    settings, _ = recovery_collection
    settings = settings.model_copy(update={"worker_poll_seconds": 0.02})
    _, responses = model_server
    offline, refused = refuse_postgres_reconnect
    unblock = Event()
    responses.append((200, {"data": [{"embedding": [1.0] * 1024}]}, unblock))

    with TestClient(create_app(settings)) as client:
        knowledge_id = save_knowledge(client)

        async def run_through_outage():
            worker = asyncio.create_task(run_worker(settings))
            try:
                await asyncio.to_thread(wait_for_status, client, knowledge_id, "processing")
                await disconnect_postgres_sessions(settings.database_url)
                offline.set()
                unblock.set()
                assert await asyncio.to_thread(refused.wait, 5)
                offline.clear()
                await execute_fixture_sql(
                    settings.database_url,
                    "UPDATE knowledge_chunks SET lease_expires_at = now() WHERE id = $1",
                    knowledge_id,
                )
                recovered = await asyncio.to_thread(wait_for_status, client, knowledge_id, "indexed")
                assert recovered["attempt_count"] == 2
            finally:
                unblock.set()
                offline.clear()
                worker.cancel()
                with suppress(asyncio.CancelledError):
                    await worker

        asyncio.run(run_through_outage())
