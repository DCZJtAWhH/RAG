from math import isfinite
from typing import NamedTuple

import httpx

from rag_service.integrations.errors import UpstreamError
from rag_service.settings import Settings

EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIMENSIONS = 1024
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"


class RerankHit(NamedTuple):
    index: int
    score: float


class SiliconFlow:
    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        self.client = client
        self.base_url = str(settings.siliconflow_base_url).rstrip("/")
        self.api_key = settings.siliconflow_api_key
        self.timeout = settings.upstream_timeout_seconds

    async def embed(self, text: str) -> list[float]:
        data = await self.post("/embeddings", {"model": EMBEDDING_MODEL, "input": text})
        try:
            vector = data["data"][0]["embedding"]
            if not isinstance(vector, list) or len(vector) != EMBEDDING_DIMENSIONS:
                raise ValueError
            if not all(type(value) in (int, float) and isfinite(value) for value in vector):
                raise ValueError
        except (KeyError, IndexError, TypeError, ValueError, OverflowError) as error:
            raise UpstreamError("硅基流动未返回有效的 1024 维向量。", retryable=False) from error
        return vector

    async def rerank(self, query: str, documents: list[str], top_n: int) -> list[RerankHit]:
        data = await self.post(
            "/rerank", {"model": RERANK_MODEL, "query": query, "documents": documents, "top_n": top_n}
        )
        hits = []
        seen = set()
        try:
            results = data["results"]
            if not isinstance(results, list) or len(results) != top_n:
                raise ValueError
            for result in results:
                index = result["index"]
                score = result["relevance_score"]
                if type(index) is not int or not 0 <= index < len(documents) or index in seen:
                    raise ValueError
                if type(score) not in (int, float) or not isfinite(score):
                    raise ValueError
                hits.append(RerankHit(index, score))
                seen.add(index)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise UpstreamError("硅基流动未返回有效的精排结果。", retryable=True) from error
        return sorted(hits, key=lambda hit: hit.score, reverse=True)

    async def check_connection(self) -> None:
        await self._request("GET", "/models")

    async def _request(self, method: str, path: str, body: dict | None = None) -> httpx.Response:
        if self.api_key is None or not self.api_key.get_secret_value().strip():
            raise UpstreamError("缺少硅基流动 API 密钥。", retryable=False)

        try:
            response = await self.client.request(
                method,
                f"{self.base_url}{path}",
                json=body,
                headers={"Authorization": f"Bearer {self.api_key.get_secret_value()}"},
                timeout=self.timeout,
            )
            response.raise_for_status()
        except httpx.TimeoutException as error:
            raise UpstreamError("硅基流动请求超时。", retryable=True) from error
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            raise UpstreamError(
                f"硅基流动请求失败（HTTP {status}）。",
                retryable=status in (408, 429) or status >= 500,
            ) from error
        except httpx.RequestError as error:
            raise UpstreamError("无法连接硅基流动。", retryable=True) from error
        return response

    async def post(self, path: str, body: dict) -> dict:
        response = await self._request("POST", path, body)
        try:
            data = response.json()
        except ValueError as error:
            raise UpstreamError("硅基流动返回了无效响应。", retryable=True) from error
        if not isinstance(data, dict):
            raise UpstreamError("硅基流动返回了无效响应。", retryable=True)
        return data
