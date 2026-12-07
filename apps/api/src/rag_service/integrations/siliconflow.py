from math import isfinite

import httpx

from rag_service.integrations.errors import UpstreamError
from rag_service.settings import Settings

EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIMENSIONS = 1024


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

    async def post(self, path: str, body: dict) -> dict:
        if self.api_key is None or not self.api_key.get_secret_value().strip():
            raise UpstreamError("缺少硅基流动 API 密钥。", retryable=False)

        try:
            response = await self.client.post(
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

        try:
            data = response.json()
        except ValueError as error:
            raise UpstreamError("硅基流动返回了无效响应。", retryable=True) from error
        if not isinstance(data, dict):
            raise UpstreamError("硅基流动返回了无效响应。", retryable=True)
        return data
