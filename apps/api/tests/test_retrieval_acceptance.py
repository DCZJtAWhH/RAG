import asyncio
import json
import os
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pymilvus import MilvusClient

from rag_service.app import create_app
from rag_service.integrations.milvus import connection_options, initialize_collection
from rag_service.settings import Settings
from rag_service.worker import run_worker


def test_fixed_corpus_hybrid_retrieval_with_hosted_models(test_database_url):
    uri = os.environ.get("RAG_TEST_MILVUS_URI")
    api_key = os.environ.get("RAG_TEST_REAL_SILICONFLOW_API_KEY")
    if not uri or not api_key:
        pytest.skip("Set RAG_TEST_MILVUS_URI and RAG_TEST_REAL_SILICONFLOW_API_KEY for hosted-model acceptance")
    settings = Settings(
        database_url=test_database_url,
        milvus_uri=uri,
        milvus_collection=f"rag_test_{uuid4().hex}",
        siliconflow_base_url="https://api.siliconflow.cn/v1",
        siliconflow_api_key=api_key,
    )
    fixture = Path(__file__).with_name("fixtures") / "retrieval_acceptance.json"
    corpus = json.loads(fixture.read_text(encoding="utf-8"))

    async def index_corpus(size):
        for _ in range(size):
            await run_worker(settings, once=True)

    with closing(MilvusClient(**connection_options(settings))) as milvus:
        try:
            initialize_collection(settings)
            with TestClient(create_app(settings)) as client:
                ids = {}
                for name, knowledge in corpus["knowledge"].items():
                    saved = client.post("/api/v1/knowledge", json=knowledge)
                    assert saved.status_code == 201
                    ids[name] = saved.json()["id"]
                assert len(set(ids.values())) > 10
                asyncio.run(index_corpus(len(ids)))
                indexed = client.get("/api/v1/knowledge?status=indexed")
                assert indexed.status_code == 200
                assert {item["id"] for item in indexed.json()["items"]} == set(ids.values())

                for scenario in corpus["queries"]:
                    expected = scenario["expected"]
                    query = {key: value for key, value in scenario.items() if key != "expected"}
                    search = client.post("/api/v1/retrieval/search", json=query)
                    assert search.status_code == 200, search.json()
                    results = search.json()["results"]
                    result_ids = [hit["knowledge_id"] for hit in results]
                    assert ids[expected] in result_ids[:10]
                    assert [hit["rerank_score"] for hit in results] == sorted(
                        (hit["rerank_score"] for hit in results), reverse=True
                    )
                    matching = results[result_ids.index(ids[expected])]
                    original = corpus["knowledge"][expected]
                    assert {key: matching[key] for key in original} == original
                    if category := query.get("category"):
                        assert all(hit["category"] == category for hit in results)
                        assert ids["K05"] not in result_ids
                        assert len(results) == 4
                    else:
                        assert len(results) == 10
                    print(f"{expected} ID {ids[expected]} ranked {result_ids.index(ids[expected]) + 1}, returned {len(results)}")

            tuned = settings.model_copy(update={
                "retrieval_dense_top_k": 3,
                "retrieval_bm25_top_k": 4,
                "retrieval_fusion_top_k": 3,
                "retrieval_rerank_top_k": 2,
            })
            with TestClient(create_app(tuned)) as client:
                search = client.post("/api/v1/retrieval/search", json={"query": "E1007"})
                assert search.status_code == 200
                body = search.json()
                assert len(body["results"]) == 2
                assert body["debug"]["top_k"] == {"dense": 3, "bm25": 4, "fusion": 3, "rerank": 2}
                assert body["debug"]["candidate_counts"] == {"fused": 3, "indexed": 3, "returned": 2}
        finally:
            if milvus.has_collection(settings.milvus_collection, timeout=10):
                milvus.drop_collection(settings.milvus_collection, timeout=10)
