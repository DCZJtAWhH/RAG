import asyncio
import json
from collections import Counter
from contextlib import suppress

import asyncpg
import grpc
import httpx
from fastapi.testclient import TestClient
from pymilvus import AsyncMilvusClient, RRFRanker
from sqlalchemy.engine import make_url

from rag_service.app import create_app
from rag_service.backend import connect_backend
from rag_service.worker import index_one, run_worker


EVALUATION = "/api/v1/evaluation"


def submit_run(client, name, cases):
    imported = client.post(
        f"{EVALUATION}/datasets/import",
        params={"name": name},
        content="\n".join(json.dumps(case, ensure_ascii=False) for case in cases).encode(),
    )
    assert imported.status_code == 201, imported.text
    queued = client.post(f"{EVALUATION}/runs", json={"version_id": imported.json()["id"]})
    assert queued.status_code == 201, queued.text
    run = queued.json()
    return run, f"{EVALUATION}/runs/{run['id']}"


async def wait_for_run(client, settings, path):
    worker = asyncio.create_task(run_worker(settings))
    try:
        async with asyncio.timeout(30):
            while True:
                if worker.done():
                    await worker
                run = (await asyncio.to_thread(client.get, path)).json()
                if run["status"] in {"completed", "completed_with_failures", "failed"}:
                    return run
                await asyncio.sleep(0.05)
    finally:
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker


def save_knowledge(client, query, category, answer):
    response = client.post("/api/v1/knowledge", json={
        "category": category, "questions": [query], "answer": answer,
    })
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_four_milvus_paths_keep_exact_category_and_complete_progress_together(backend_settings):
    settings = backend_settings.model_copy(update={"evaluation_enabled": True})
    category = '外设 "甲" \\ 测试'
    query = "如何点亮键盘键帽背光？"
    with TestClient(create_app(settings)) as client:
        expected = save_knowledge(client, query, category, "组合键打开背光。")
        save_knowledge(client, query, "其他", "相同关键词但分类不同。")
        asyncio.run(run_worker(settings, once=True))
        asyncio.run(run_worker(settings, once=True))
        run, path = submit_run(client, "四路分类", [
            {"case_id": "精确分类", "query": query, "category": category, "expected_knowledge_ids": [expected]},
        ])
        assert run["schemes"] == ["bm25", "dense", "rrf", "rrf_rerank"]
        assert run["configuration"]["top_k"] == {"bm25": 50, "dense": 50, "fusion": 50, "final": 10}

        asyncio.run(run_worker(settings, once=True))
        partial = client.get(path).json()
        assert partial["status"] == "processing"
        assert partial["completed_cases"] == 0
        assert asyncio.run(wait_for_run(client, settings, path))["completed_cases"] == 1

        results = client.get(f"{path}/cases").json()[0]["results"]
        stage_sets = {
            "bm25": {"recall", "postgres", "total"},
            "dense": {"embedding", "recall", "postgres", "total"},
            "rrf": {"embedding", "recall", "postgres", "total"},
            "rrf_rerank": {"embedding", "recall", "postgres", "rerank", "total"},
        }
        for scheme, stages in stage_sets.items():
            result = results[scheme]
            assert result["status"] == "succeeded"
            assert result["outcome"] == "hit"
            assert [(hit["knowledge_id"], hit["rank"]) for hit in result["results"]] == [(expected, 1)]
            assert result["timings_ms"].keys() == stages
        for scheme in ("rrf", "rrf_rerank"):
            assert results[scheme]["recall_candidates"] == [{"knowledge_id": expected, "rank": 1}]
        assert results["rrf_rerank"]["results"][0]["rerank_score"] == -0.25


def test_diagnostics_locate_filters_rank_boundary_and_scheme_failure(
    backend_settings, model_server, monkeypatch
):
    settings = backend_settings.model_copy(update={
        "evaluation_enabled": True, "worker_max_attempts": 1, "worker_poll_seconds": 0.02,
        "retrieval_dense_top_k": 2, "retrieval_bm25_top_k": 3, "retrieval_fusion_top_k": 4,
    })
    category = "诊断验收"
    boundary, filtered, limited, empty = "精排边界", "候选回查", "向量限流", "融合空结果"

    async def index_fixture(count):
        async with connect_backend(settings) as (sessions, index, models):
            for _ in range(count):
                assert await index_one(sessions, models, index, settings)

    with TestClient(create_app(settings)) as client:
        records = [save_knowledge(client, f"知识 {i}", category, f"内容 {i}") for i in range(12)]
        foreign = save_knowledge(client, "旧分类候选", "其他", "分类已经改变。")
        asyncio.run(index_fixture(len(records) + 1))
        unreleased = save_knowledge(client, "尚未发布的候选", category, "需保留状态过滤原因。")
        _, responses = model_server
        responses.append((400, {}))

        top, late = records[0], records[10]
        versions = {
            boundary: ([late, *records[1:10]], records),
            filtered: ([unreleased, foreign], [unreleased, foreign]),
            limited: ([top], [top]),
            empty: ([], []),
        }
        categories = {"category": category}
        model_vectors = {name: rank for rank, name in enumerate(versions, 1)}
        name_for_vector = {rank: name for name, rank in model_vectors.items()}
        call_counts = {name: Counter() for name in versions}
        request = httpx.AsyncClient.request

        async def model_request(http, method, url, **kwargs):
            data = kwargs.get("json") or {}
            if url.endswith("/embeddings") and data["input"] in versions:
                query = data["input"]
                call_counts[query]["embedding"] += 1
                reply = {"data": [{"embedding": [model_vectors[query]] + [1] * 1023}]}
            elif url.endswith("/rerank") and data["query"] in versions:
                query = data["query"]
                call_counts[query]["rerank"] += 1
                order = list(range(data["top_n"]))
                if query == boundary:
                    assert len(data["documents"]) == data["top_n"] == 12
                    order = [*range(1, 10), 11, 0, 10]
                reply = {"results": [
                    {"index": index, "relevance_score": 1 - rank / 20}
                    for rank, index in enumerate(order)
                ]}
            else:
                return await request(http, method, url, **kwargs)
            return httpx.Response(200, json=reply, request=httpx.Request(method, url))

        async def search(_milvus, _collection, *, data, anns_field, search_params, filter, filter_params, limit, **_):
            assert filter == "category == {category}"
            assert filter_params == categories and limit == 50
            if anns_field == "sparse":
                assert search_params["metric_type"] == "BM25"
                query = data[0]
                call_counts[query]["bm25"] += 1
            else:
                assert anns_field == "dense" and search_params["metric_type"] == "COSINE"
                query = name_for_vector[data[0][0]]
                call_counts[query]["dense"] += 1
                if query == limited:
                    raise grpc.aio.AioRpcError(
                        grpc.StatusCode.RESOURCE_EXHAUSTED, grpc.aio.Metadata(), grpc.aio.Metadata(),
                        details="private diagnostic context",
                    )
            return [[{"id": top}]]

        async def hybrid_search(_milvus, _collection, *, reqs, ranker, limit, **_):
            assert isinstance(ranker, RRFRanker) and limit == 50
            assert [(req.anns_field, req.limit, req.expr, req.expr_params) for req in reqs] == [
                ("dense", 50, "category == {category}", categories),
                ("sparse", 50, "category == {category}", categories),
            ]
            query = reqs[1].data[0]
            assert name_for_vector[reqs[0].data[0][0]] == query
            index = call_counts[query]["fusion"]
            call_counts[query]["fusion"] += 1
            return [[{"id": item} for item in versions[query][index]]]

        monkeypatch.setattr(httpx.AsyncClient, "request", model_request)
        monkeypatch.setattr(AsyncMilvusClient, "search", search)
        monkeypatch.setattr(AsyncMilvusClient, "hybrid_search", hybrid_search)
        _, path = submit_run(client, "分阶段诊断", [
            {"case_id": query, "query": query, "category": category, "expected_knowledge_ids": expected}
            for query, expected in [(boundary, [top, late]), (filtered, [unreleased]), (limited, [top]), (empty, [top])]
        ])
        progress = asyncio.run(wait_for_run(client, settings, path))
        assert progress["status"] == "completed_with_failures"
        assert (progress["completed_cases"], progress["failed_cases"]) == (4, 1)
        assert call_counts == {
            boundary: Counter(bm25=1, dense=1, embedding=3, fusion=2, rerank=1),
            filtered: Counter(bm25=1, dense=1, embedding=3, fusion=2),
            limited: Counter(bm25=1, dense=1, embedding=3, fusion=2, rerank=1),
            empty: Counter(bm25=1, dense=1, embedding=3, fusion=2),
        }

        results = {item["case_id"]: item["results"] for item in client.get(f"{path}/cases").json()}
        assert results[boundary]["rrf"]["recall_candidates"][0] == {"knowledge_id": late, "rank": 1}
        rerank = results[boundary]["rrf_rerank"]
        assert rerank["recall_candidates"][0] == {"knowledge_id": top, "rank": 1}
        assert rerank["filtered_candidates"][0] == {
            "knowledge_id": top, "rank": 1, "recall_rank": 1, "rerank_rank": 11, "rerank_score": 0.5,
        }
        assert rerank["filtered_candidates"][10]["rerank_rank"] == 12
        assert [hit["knowledge_id"] for hit in rerank["results"]] == [*records[1:10], records[11]]
        assert rerank["diagnostics"] == [
            {"reason": "rerank_dropped", "knowledge_id": top}, {"reason": "miss", "knowledge_id": late},
        ]
        filtered_result = results[filtered]["rrf"]
        assert filtered_result["filtered_candidates"] == []
        assert filtered_result["recall_candidates"] == [
            {"knowledge_id": unreleased, "rank": 1, "filter_reason": "state_filtered"},
            {"knowledge_id": foreign, "rank": 2, "filter_reason": "category_mismatch"},
        ]
        assert results[limited]["dense"]["error_stage"] == "recall"
        assert "召回受限" in results[limited]["dense"]["error_summary"]
        assert "private diagnostic context" not in results[limited]["dense"]["error_summary"]
        assert results[limited]["dense"]["diagnostics"] == [{"reason": "failed", "knowledge_id": None}]
        for reason, expected in {
            "miss": [boundary, filtered, empty], "state_filtered": [filtered], "category_mismatch": [filtered],
            "rerank_dropped": [boundary], "failed": [limited],
        }.items():
            categories = client.get(f"{path}/cases", params={"filter": reason}).json()
            assert [item["case_id"] for item in categories] == expected
        report = client.get(f"{path}/report").json()["schemes"]
        assert report["rrf"]["fusion_recall_at_50"] == {"value": 0.625, "sample_count": 4}
        assert report["dense"]["error_rate"] == {"value": 0.25, "sample_count": 4}
        assert all("fusion_recall_at_50" not in report[scheme] for scheme in ("bm25", "dense", "rrf_rerank"))


async def fixture_sql(settings, statement, *parameters):
    dsn = make_url(settings.database_url).set(drivername="postgresql").render_as_string(hide_password=False)
    connection = await asyncpg.connect(dsn)
    try:
        await connection.execute(statement, *parameters)
    finally:
        await connection.close()


def test_rrf_fusion_sample_survives_a_later_postgres_error(backend_settings, monkeypatch):
    settings = backend_settings.model_copy(update={"evaluation_enabled": True, "worker_max_attempts": 1})
    query, category = "PostgreSQL 回查失败", "后续阶段"
    with TestClient(create_app(settings)) as client:
        expected = save_knowledge(client, query, category, "已召回的标注知识。")
        asyncio.run(run_worker(settings, once=True))
        _, path = submit_run(client, "融合成功后回查失败", [
            {"case_id": "回查故障", "query": query, "category": category, "expected_knowledge_ids": [expected]},
        ])

        async def verify_partial_failure():
            await run_worker(settings, once=True)
            await run_worker(settings, once=True)

            async def fused(_milvus, _collection, **_kwargs):
                await fixture_sql(settings, "ALTER TABLE knowledge_chunks RENAME TO temporarily_unavailable")
                return [[{"id": expected}]]

            with monkeypatch.context() as milvus:
                milvus.setattr(AsyncMilvusClient, "hybrid_search", fused)
                try:
                    await run_worker(settings, once=True)
                finally:
                    await fixture_sql(settings, "ALTER TABLE IF EXISTS temporarily_unavailable RENAME TO knowledge_chunks")

        asyncio.run(verify_partial_failure())
        result = client.get(f"{path}/cases").json()[0]["results"]["rrf"]
        assert result["error_stage"] == "postgres"
        assert result["recall_candidates"] == [{"knowledge_id": expected, "rank": 1}]
        assert "filtered_candidates" not in result
        summary = client.get(f"{path}/report").json()["schemes"]["rrf"]
        assert summary["fusion_recall_at_50"] == {"value": 1, "sample_count": 1}
        assert summary["recall_at_10"] == {"value": None, "sample_count": 0}
        assert summary["p95_ms"] == {"value": None, "sample_count": 0}
        assert summary["error_rate"] == {"value": 1, "sample_count": 1}
        assert asyncio.run(wait_for_run(client, settings, path))["completed_cases"] == 1


def test_queued_bm25_only_run_retains_its_original_configuration(backend_settings):
    settings = backend_settings.model_copy(update={"evaluation_enabled": True})
    legacy_config = {
        "models": {"bm25": "Milvus BM25"},
        "top_k": {"bm25": 50, "final": 10},
        "code_version": "v1.1-bm25-baseline",
    }
    with TestClient(create_app(settings)) as client:
        run, path = submit_run(client, "历史 BM25 运行", [
            {"case_id": "旧题", "query": "旧题集里的库外问题", "expected_knowledge_ids": []},
        ])
        # Restore the queue shape persisted by the BM25-only release before running its Worker.
        asyncio.run(fixture_sql(
            settings, "DELETE FROM evaluation_results WHERE run_id = $1 AND scheme != 'bm25'", run["id"],
        ))
        asyncio.run(fixture_sql(
            settings, "UPDATE evaluation_runs SET schemes = '[\"bm25\"]'::jsonb, configuration = $2::jsonb WHERE id = $1",
            run["id"], json.dumps(legacy_config),
        ))
        asyncio.run(run_worker(settings, once=True))
        actual = client.get(path).json()
        assert actual["status"] == "completed"
        assert actual["completed_cases"] == 1
        assert actual["schemes"] == ["bm25"]
        assert actual["configuration"] == legacy_config
        assert set(client.get(f"{path}/report").json()["schemes"]) == {"bm25"}
