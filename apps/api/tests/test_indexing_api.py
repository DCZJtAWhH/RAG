import asyncio
import os
from contextlib import closing
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from rag_service.app import create_app
from rag_service.settings import Settings


def test_indexed_knowledge_is_immediately_searchable_through_api(test_database_url, model_server):
    milvus_uri = os.environ.get("RAG_TEST_MILVUS_URI")
    model_url = os.environ.get("RAG_TEST_SILICONFLOW_BASE_URL", model_server[0])
    if not milvus_uri:
        pytest.skip("RAG_TEST_MILVUS_URI is required for indexing and retrieval integration")

    from pymilvus import MilvusClient

    from rag_service.integrations.milvus import initialize_collection
    from rag_service.worker import run_worker

    settings = Settings(
        database_url=test_database_url,
        milvus_uri=milvus_uri,
        milvus_collection=f"rag_test_{uuid4().hex}",
        siliconflow_base_url=model_url,
        siliconflow_api_key=os.environ.get("RAG_TEST_SILICONFLOW_API_KEY", "rag-test"),
    )
    with closing(MilvusClient(uri=milvus_uri)) as milvus:
        try:
            initialize_collection(settings)
            with TestClient(create_app(settings)) as client:
                payload = {
                    "category": '设备"支持',
                    "questions": ["如何打开 X1 Carbon Gen 12 键盘背光？", "键盘灯怎么开？"],
                    "answer": "按 Fn 和空格键。",
                }
                saved = client.post("/api/v1/knowledge", json=payload)
                assert saved.status_code == 201
                knowledge_id = saved.json()["id"]
                assert saved.json()["status"] == "pending"

                query = {"query": "X1 Carbon Gen 12 键盘灯怎么开"}
                before = client.post("/api/v1/retrieval/search", json=query)
                assert before.status_code == 200
                assert before.json()["results"] == []
                assert before.json()["debug"]["candidate_counts"] == {"fused": 0, "indexed": 0, "returned": 0}

                asyncio.run(run_worker(settings, once=True))

                indexed = client.get("/api/v1/knowledge?status=indexed").json()["items"]
                (record,) = indexed
                assert record["id"] == knowledge_id
                assert record["indexed_at"]

                search = client.post("/api/v1/retrieval/search", json=query)
                assert search.status_code == 200
                (hit,) = search.json()["results"]
                expected = {"knowledge_id": knowledge_id, **payload}
                assert {key: hit[key] for key in expected} == expected
                assert hit["fusion_rank"] == 1
                assert isinstance(hit["rerank_score"], (int, float))
                debug = search.json()["debug"]
                assert debug["top_k"] == {"dense": 50, "bm25": 50, "fusion": 50, "rerank": 10}
                assert debug["candidate_counts"] == {"fused": 1, "indexed": 1, "returned": 1}
                assert set(debug["timings_ms"]) == {"embedding", "recall", "postgres", "rerank", "total"}
                assert all(value >= 0 for value in debug["timings_ms"].values())
                matching = client.post("/api/v1/retrieval/search", json={**query, "category": '设备"支持'})
                assert matching.status_code == 200
                assert matching.json()["results"] == [hit]
                other = client.post("/api/v1/retrieval/search", json={**query, "category": "设备"})
                assert other.status_code == 200
                assert other.json()["debug"]["candidate_counts"] == {"fused": 0, "indexed": 0, "returned": 0}
                assert other.json()["results"] == []

                stored = milvus.get(
                    settings.milvus_collection,
                    ids=[knowledge_id],
                    output_fields=["category", "text", "dense"],
                    consistency_level="Strong",
                    timeout=10,
                )
                assert len(stored) == 1
                assert stored[0]["category"] == payload["category"]
                assert stored[0]["text"] == "问：如何打开 X1 Carbon Gen 12 键盘背光？\n问：键盘灯怎么开？\n答：按 Fn 和空格键。"
                assert len(stored[0]["dense"]) == 1024
        finally:
            if milvus.has_collection(settings.milvus_collection, timeout=10):
                milvus.drop_collection(settings.milvus_collection, timeout=10)
