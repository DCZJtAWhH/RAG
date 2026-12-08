import asyncio
import json
from contextlib import suppress
from time import sleep

import asyncpg
import grpc

from fastapi.testclient import TestClient
from pymilvus import AsyncMilvusClient
from sqlalchemy.engine import make_url

from rag_service.app import create_app
from rag_service.backend import connect_backend
from rag_service.worker import evaluate_one, run_worker


EVALUATION = "/api/v1/evaluation"


def jsonl(*cases):
    return "\n".join(json.dumps(case, ensure_ascii=False) for case in cases).encode()


async def advance_evaluation(settings, items):
    async with connect_backend(settings) as (sessions, index, models):
        for _ in range(items):
            assert await evaluate_one(sessions, models, index, settings)


def test_evaluation_requires_test_deployment_opt_in(knowledge_client):
    assert knowledge_client.get(f"{EVALUATION}/datasets").status_code == 404


def test_jsonl_import_is_atomic_and_edits_create_immutable_versions(backend_settings):
    settings = backend_settings.model_copy(update={"evaluation_enabled": True})
    with TestClient(create_app(settings)) as client:
        first = {"case_id": "键盘", "query": "  如何打开灯？  ", "category": " 外设 ",
                 "tags": ["中文"], "expected_knowledge_ids": [1, 2]}
        second = {"case_id": "库外", "query": "天气如何？", "expected_knowledge_ids": []}
        bad_inputs = [
            (jsonl(first, first), "case_id"),
            (jsonl(first) + b"\n\xff", "UTF-8"),
            (jsonl(first) + b"\n{", "JSON"),
            (jsonl(first, second | {"expected_knowledge_ids": [2, 2]}), "expected_knowledge_ids"),
        ]
        before = client.get(f"{EVALUATION}/datasets").json()
        for raw, reason in bad_inputs:
            failure = client.post(f"{EVALUATION}/datasets/import", params={"name": "验收"}, content=raw)
            assert failure.status_code == 422
            assert failure.json()["detail"]["line"] == 2
            assert reason in failure.json()["detail"]["message"]
            assert client.get(f"{EVALUATION}/datasets").json() == before

        response = client.post(f"{EVALUATION}/datasets/import", params={"name": "验收"}, content=jsonl(first, second))
        assert response.status_code == 201, response.text
        original = response.json()
        assert original["version"] == 1
        assert original["cases"][0] == first | {"query": "如何打开灯？", "category": "外设"}
        assert original["cases"][1]["expected_knowledge_ids"] == []

        dataset_id = original["dataset_id"]
        path = f"{EVALUATION}/datasets/{dataset_id}/versions"
        failure = client.post(path, json={"cases": [first, second | {"query": " "}]})
        assert failure.status_code == 422 and failure.json()["detail"]["line"] == 2
        updated = client.post(path, json={"cases": [first | {"query": "灯在哪开？"}, second]})
        assert updated.status_code == 201, updated.text
        assert updated.json()["version"] == 2
        assert updated.json()["cases"][0]["query"] == "灯在哪开？"
        assert client.get(f"{path}/1").json() == original


def test_bm25_run_validates_annotations_and_reports_indexed_knowledge(backend_settings):
    settings = backend_settings.model_copy(update={"evaluation_enabled": True, "evaluation_code_version": "test-1"})
    with TestClient(create_app(settings)) as client:
        knowledge = client.post("/api/v1/knowledge", json={
            "category": "外设", "questions": ["怎么打开键盘灯"], "answer": "按 Fn 加空格键。"
        }).json()["id"]
        matching = {"case_id": "匹配", "query": "怎么打开键盘灯", "category": "外设",
                    "expected_knowledge_ids": [knowledge]}
        with_missing = matching | {"expected_knowledge_ids": [knowledge, 2**63 - 1]}
        wrong_category = matching | {"category": "软件"}
        for case, reason, knowledge_id in [(with_missing, "missing", 2**63 - 1),
                                           (wrong_category, "category_mismatch", knowledge)]:
            version = client.post(f"{EVALUATION}/datasets/import", params={"name": "错误标注"},
                                  content=jsonl(case)).json()
            failure = client.post(f"{EVALUATION}/runs", json={"version_id": version["id"]})
            assert failure.status_code == 422
            assert failure.json()["detail"] == [{
                "case_id": "匹配", "knowledge_id": knowledge_id, "reason": reason
            }]

        outside = {"case_id": "库外", "query": "天气如何？", "expected_knowledge_ids": []}
        version = client.post(f"{EVALUATION}/datasets/import", params={"name": "BM25 基线"},
                              content=jsonl(matching, outside)).json()
        queued = client.post(f"{EVALUATION}/runs", json={"version_id": version["id"]})
        assert queued.status_code == 201, queued.text
        run = queued.json()
        assert run["status"] == "pending"
        assert run["total_cases"] == 2
        assert run["configuration"] == {
            "models": {"bm25": "Milvus BM25", "embedding": "BAAI/bge-m3", "rerank": "BAAI/bge-reranker-v2-m3"},
            "top_k": {"bm25": 50, "dense": 50, "fusion": 50, "final": 10}, "code_version": "test-1",
        }
        path = f"{EVALUATION}/runs/{run['id']}"
        assert client.get(f"{path}/report").json()["schemes"]["bm25"]["hit_at_10"] == {
            "value": None, "sample_count": 0
        }

        # Run creation above succeeded while the annotated record was still awaiting indexing.
        asyncio.run(run_worker(settings, once=True))
        asyncio.run(advance_evaluation(settings, 7))
        done = client.get(path).json()
        assert done["status"] == "completed"
        assert done["completed_cases"] == 2
        assert done["failed_cases"] == 0
        report = client.get(f"{path}/report").json()["schemes"]["bm25"]
        assert report["hit_at_10"] == {"value": 1, "sample_count": 1}
        assert report["recall_at_10"] == {"value": 1, "sample_count": 1}
        assert report["mrr_at_10"] == {"value": 1, "sample_count": 1}
        assert report["p95_ms"]["sample_count"] == 2
        assert report["error_rate"] == {"value": 0, "sample_count": 2}
        cases = client.get(f"{path}/cases").json()
        assert cases[0]["results"]["bm25"]["results"][0] == {
            "knowledge_id": knowledge, "rank": 1, "category": "外设",
            "questions": ["怎么打开键盘灯"], "answer": "按 Fn 加空格键。"
        }
        assert cases[1]["results"]["bm25"]["outcome"] == "out_of_corpus"


def test_worker_resumes_saved_results_and_preserves_queue_order(backend_settings, monkeypatch):
    settings = backend_settings.model_copy(update={
        "evaluation_enabled": True, "worker_attempt_timeout_seconds": 8,
        "worker_lease_seconds": 10, "worker_max_attempts": 2, "worker_retry_delay_seconds": 0.01,
    })
    calls = []

    with TestClient(create_app(settings)) as client:
        cases = [
            {"case_id": query, "query": query, "expected_knowledge_ids": []}
            for query in ["已保存", "中断", "限流", "最后一题"]
        ]
        version = client.post(f"{EVALUATION}/datasets/import", params={"name": "恢复验收"},
                              content=jsonl(*cases)).json()
        first_id = client.post(f"{EVALUATION}/runs", json={"version_id": version["id"]}).json()["id"]
        next_id = client.post(f"{EVALUATION}/runs", json={"version_id": version["id"]}).json()["id"]
        running = f"{EVALUATION}/runs/{first_id}"
        queued = f"{EVALUATION}/runs/{next_id}"

        async def search(*args, data, anns_field, **kwargs):
            if anns_field != "sparse":
                return [[]]
            query = data[0]
            calls.append(query)
            if query == "中断" and calls.count(query) == 1:
                entered.set()
                await asyncio.Future()
            if query == "限流" and calls.count(query) <= 2:
                raise grpc.aio.AioRpcError(
                    grpc.StatusCode.RESOURCE_EXHAUSTED, grpc.aio.Metadata(), grpc.aio.Metadata(),
                    details="test-private-details",
                )
            return [[]]

        async def interrupt():
            nonlocal entered
            entered = asyncio.Event()
            task = asyncio.create_task(run_worker(settings, once=True))
            try:
                await asyncio.wait_for(entered.wait(), 5)
                await run_worker(settings, once=True)
                assert client.get(queued).json()["status"] == "pending"
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

        entered = None
        monkeypatch.setattr(AsyncMilvusClient, "search", search)
        asyncio.run(run_worker(settings, once=True))
        asyncio.run(advance_evaluation(settings, 3))
        committed = client.get(f"{running}/cases").json()[0]
        assert committed["results"]["bm25"]["status"] == "succeeded"
        asyncio.run(interrupt())
        assert client.get(running).json()["completed_cases"] == 1

        async def expire_interrupted_lease():
            dsn = make_url(settings.database_url).set(drivername="postgresql").render_as_string(hide_password=False)
            connection = await asyncpg.connect(dsn)
            try:
                await connection.execute(
                    "UPDATE evaluation_results SET lease_expires_at = now() "
                    "WHERE run_id = $1 AND case_id = '中断'", first_id,
                )
            finally:
                await connection.close()

        asyncio.run(expire_interrupted_lease())
        asyncio.run(advance_evaluation(settings, 5))
        sleep(settings.worker_retry_delay_seconds)
        asyncio.run(advance_evaluation(settings, 8))

        run = client.get(running).json()
        assert run["status"] == "completed_with_failures"
        assert run["completed_cases"] == 4
        assert run["failed_cases"] == 1
        assert client.get(queued).json()["status"] == "pending"
        final = client.get(f"{running}/cases").json()
        assert final[0] == committed
        assert len(final) == 4
        failed = final[2]["results"]["bm25"]
        assert failed["outcome"] == "failed"
        assert failed["error_stage"] == "recall"
        assert "召回受限" in failed["error_summary"]
        assert "test-private-details" not in failed["error_summary"]
        assert client.get(f"{running}/report").json()["schemes"]["bm25"]["error_rate"] == {
            "value": 0.25, "sample_count": 4
        }
        assert calls == ["已保存", "中断", "中断", "限流", "限流", "最后一题"]
        asyncio.run(advance_evaluation(settings, 4))
        assert client.get(queued).json()["completed_cases"] == 1
        asyncio.run(advance_evaluation(settings, 12))
        assert client.get(queued).json()["status"] == "completed"


def test_bm25_excludes_milvus_candidates_until_knowledge_is_indexed(backend_settings, model_server, monkeypatch):
    settings = backend_settings.model_copy(update={"evaluation_enabled": True, "worker_max_attempts": 1})
    with TestClient(create_app(settings)) as client:
        category = "状态过滤"
        knowledge = client.post("/api/v1/knowledge", json={
            "category": category, "questions": ["正在建库的问题"], "answer": "建库后可见。"
        }).json()["id"]
        case = {"case_id": "过滤", "query": "正在建库的问题", "category": category,
                "expected_knowledge_ids": [knowledge]}
        version = client.post(f"{EVALUATION}/datasets/import", params={"name": "未发布知识"},
                              content=jsonl(case)).json()
        run = client.post(f"{EVALUATION}/runs", json={"version_id": version["id"]})
        assert run.status_code == 201
        path = f"{EVALUATION}/runs/{run.json()['id']}"

        async def search(*_args, **_kwargs):
            return [[{"id": knowledge}]]

        # Simulate Milvus visibility before the knowledge record reaches indexed in PostgreSQL.
        monkeypatch.setattr(AsyncMilvusClient, "search", search)
        _, responses = model_server
        responses.append((503, {}))
        asyncio.run(run_worker(settings, once=True))
        result = client.get(f"{path}/cases").json()[0]["results"]["bm25"]
        assert result["outcome"] == "empty"
        assert result["results"] == []
        assert client.get(f"{path}/report").json()["schemes"]["bm25"]["hit_at_10"] == {
            "value": 0, "sample_count": 1
        }
