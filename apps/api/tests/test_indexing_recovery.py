import asyncio
import json
import os
from collections import deque
from contextlib import closing
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from time import monotonic, sleep
from uuid import uuid4

import asyncpg
import httpx
import pytest
from fastapi.testclient import TestClient
from pymilvus import MilvusClient
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from rag_service.app import create_app
from rag_service.integrations.errors import UpstreamError
from rag_service.integrations.milvus import MilvusIndex, initialize_collection
from rag_service.integrations.siliconflow import SiliconFlow
from rag_service.settings import Settings
from rag_service.worker import index_one, run_worker


@pytest.fixture
def model_server():
    responses = deque()

    class Embeddings(BaseHTTPRequestHandler):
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


def test_manual_retry_requeues_only_failed_knowledge_and_keeps_its_id(test_database_url, model_server):
    url, responses = model_server
    settings = Settings(database_url=test_database_url, siliconflow_base_url=url, siliconflow_api_key="rag-test")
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

        # Resolve the fixture without requiring Milvus.
        responses.append((400, {}))
        asyncio.run(run_worker(settings, once=True))
        assert listed_knowledge(client, knowledge_id)["attempt_count"] == 1


@pytest.mark.parametrize("http_status", [408, 429, 503])
def test_transient_failure_is_retried_at_its_due_time_then_exhausts_attempts(
    test_database_url, model_server, http_status
):
    url, responses = model_server
    settings = Settings(
        database_url=test_database_url,
        siliconflow_base_url=url,
        siliconflow_api_key="rag-test",
        worker_max_attempts=2,
        worker_retry_delay_seconds=60,
    )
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
            test_database_url, "UPDATE knowledge_chunks SET next_retry_at = now() WHERE id = $1", knowledge_id
        ))
        asyncio.run(run_worker(settings, once=True))
        failed = listed_knowledge(client, knowledge_id)
        assert failed["status"] == "failed"
        assert failed["attempt_count"] == 2
        assert failed["next_retry_at"] is None
        assert f"HTTP {http_status}" in failed["last_error"]


@pytest.mark.parametrize("max_attempts", [1, 2])
def test_interrupted_worker_is_recovered_after_lease_or_fails_when_exhausted(
    test_database_url, model_server, max_attempts
):
    url, responses = model_server
    settings = Settings(
        database_url=test_database_url,
        siliconflow_base_url=url,
        siliconflow_api_key="rag-test",
        worker_max_attempts=max_attempts,
        worker_attempt_timeout_seconds=1,
        worker_lease_seconds=1.5,
    )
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


def test_invalid_embedding_is_terminal(test_database_url, model_server):
    url, responses = model_server
    settings = Settings(database_url=test_database_url, siliconflow_base_url=url, siliconflow_api_key="rag-test")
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


def test_stale_worker_cannot_publish_indexed_for_new_claim(test_database_url, model_server):
    url, _ = model_server
    settings = Settings(database_url=test_database_url, siliconflow_base_url=url, siliconflow_api_key="rag-test")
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
def recovery_collection(test_database_url, model_server):
    uri = os.environ.get("RAG_TEST_MILVUS_URI")
    if not uri:
        pytest.skip("RAG_TEST_MILVUS_URI is required for cross-store recovery tests")
    model_url, _ = model_server
    settings = Settings(
        database_url=test_database_url,
        milvus_uri=uri,
        milvus_collection=f"rag_test_{uuid4().hex}",
        siliconflow_base_url=model_url,
        siliconflow_api_key="rag-test",
        worker_retry_delay_seconds=60,
    )
    with closing(MilvusClient(uri=uri)) as milvus:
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
