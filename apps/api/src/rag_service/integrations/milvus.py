import asyncio
import json

from grpc import RpcError, StatusCode
from pymilvus import AnnSearchRequest, AsyncMilvusClient, DataType, Function, FunctionType, MilvusClient, RRFRanker
from pymilvus.client.types import LoadState
from pymilvus.exceptions import DataNotMatchException, DataTypeNotMatchException, ErrorCode, MilvusException, ParamError

from rag_service.integrations.errors import UpstreamError
from rag_service.integrations.siliconflow import EMBEDDING_DIMENSIONS
from rag_service.settings import Settings

ID_FIELD = "id"
CATEGORY_FIELD = "category"
TEXT_FIELD = "text"
DENSE_FIELD = "dense"
SPARSE_FIELD = "sparse"
DENSE_METRIC = "COSINE"
SPARSE_METRIC = "BM25"
INDEX_SPECS = (
    (DENSE_FIELD, "AUTOINDEX", DENSE_METRIC),
    (SPARSE_FIELD, "SPARSE_INVERTED_INDEX", SPARSE_METRIC),
)
MILVUS_OPERATION_ERRORS = (MilvusException, RpcError, OSError)
MILVUS_PARAMETER_ERROR_CODES = {1100, 1101, 1102, StatusCode.INVALID_ARGUMENT, StatusCode.OUT_OF_RANGE}
MILVUS_PERMANENT_ERROR_CODES = MILVUS_PARAMETER_ERROR_CODES | {
    StatusCode.ALREADY_EXISTS,
    StatusCode.FAILED_PRECONDITION,
    StatusCode.PERMISSION_DENIED,
    StatusCode.UNAUTHENTICATED,
    StatusCode.UNIMPLEMENTED,
}


def _error_code(error: MilvusException | RpcError | OSError) -> int | StatusCode | None:
    if isinstance(error, (ParamError, DataNotMatchException, DataTypeNotMatchException)):
        return StatusCode.INVALID_ARGUMENT
    if isinstance(error, RpcError):
        return error.code()
    if isinstance(error, MilvusException):
        return error.code
    return None


def _recall_error(error: MilvusException | RpcError | OSError, label: str) -> UpstreamError:
    code = _error_code(error)
    if code == StatusCode.DEADLINE_EXCEEDED:
        summary = "超时"
    elif code in (StatusCode.RESOURCE_EXHAUSTED, ErrorCode.RATE_LIMIT):
        summary = "受限"
    else:
        summary = "失败"
    return UpstreamError(f"Milvus {label}召回{summary}。", retryable=code not in MILVUS_PERMANENT_ERROR_CODES)


def connection_options(settings: Settings) -> dict:
    return {
        "uri": str(settings.milvus_uri),
        "db_name": settings.milvus_db_name,
        "token": settings.milvus_token.get_secret_value() if settings.milvus_token else "",
        "timeout": settings.upstream_timeout_seconds,
    }


def _collection_schema(settings: Settings):
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field(ID_FIELD, DataType.INT64, is_primary=True)
    schema.add_field(CATEGORY_FIELD, DataType.VARCHAR, max_length=settings.knowledge_category_max_bytes)
    schema.add_field(
        TEXT_FIELD,
        DataType.VARCHAR,
        max_length=settings.knowledge_text_max_bytes,
        enable_analyzer=True,
        analyzer_params={"type": "chinese"},
    )
    schema.add_field(DENSE_FIELD, DataType.FLOAT_VECTOR, dim=EMBEDDING_DIMENSIONS)
    schema.add_field(SPARSE_FIELD, DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(
        Function(
            name="text_bm25",
            input_field_names=[TEXT_FIELD],
            output_field_names=[SPARSE_FIELD],
            function_type=FunctionType.BM25,
        )
    )
    return schema


def _validate_collection(description: dict, settings: Settings) -> None:
    name = settings.milvus_collection
    expected_fields = _collection_schema(settings).fields
    fields = {field["name"]: field for field in description["fields"]}
    if description["auto_id"] or description["enable_dynamic_field"]:
        raise ValueError(f"Milvus 集合 {name} 必须关闭自动 ID 和动态字段。")
    if fields.keys() != {field.name for field in expected_fields}:
        raise ValueError(f"Milvus 集合 {name} 的字段与知识索引定义不一致。")
    for expected in expected_fields:
        field = fields[expected.name]
        if field["type"] != expected.dtype or bool(field.get("is_primary")) != expected.is_primary:
            raise ValueError(f"Milvus 集合 {name} 的 {expected.name} 字段类型或主键定义不一致。")

    for field_name, required in (
        (CATEGORY_FIELD, settings.knowledge_category_max_bytes),
        (TEXT_FIELD, settings.knowledge_text_max_bytes),
    ):
        if fields[field_name]["params"].get("max_length", 0) < required:
            raise ValueError(f"Milvus 集合 {name} 的 {field_name} 字段需支持至少 {required} 字节。")
    if fields[DENSE_FIELD]["params"].get("dim") != EMBEDDING_DIMENSIONS:
        raise ValueError(f"Milvus 集合 {name} 的 {DENSE_FIELD} 字段必须为 {EMBEDDING_DIMENSIONS} 维。")

    text_params = fields[TEXT_FIELD]["params"]
    analyzer = json.loads(text_params.get("analyzer_params", "{}"))
    if text_params.get("enable_analyzer") != "true" or analyzer != {"type": "chinese"}:
        raise ValueError(f"Milvus 集合 {name} 的 {TEXT_FIELD} 字段必须启用 chinese 分析器。")
    functions = description.get("functions", [])
    if len(functions) != 1 or (
        functions[0].get("type"),
        functions[0].get("input_field_names"),
        functions[0].get("output_field_names"),
    ) != (FunctionType.BM25, [TEXT_FIELD], [SPARSE_FIELD]):
        raise ValueError(f"Milvus 集合 {name} 必须用 BM25 从 {TEXT_FIELD} 生成 {SPARSE_FIELD}。")


def _ensure_indexes(client: MilvusClient, name: str, timeout: float) -> None:
    existing = {}
    for index_name in client.list_indexes(name, timeout=timeout):
        info = client.describe_index(name, index_name, timeout=timeout)
        existing[info["field_name"]] = info

    missing = MilvusClient.prepare_index_params()
    for field, index_type, metric in INDEX_SPECS:
        if field not in existing:
            missing.add_index(field, index_type=index_type, metric_type=metric)
            continue
        info = existing[field]
        if (info["index_type"], info["metric_type"]) != (index_type, metric) or info["state"] == "Failed":
            raise ValueError(f"Milvus 集合 {name} 的 {field} 索引必须使用 {index_type} / {metric} 且可用。")
    if missing:
        client.create_index(name, index_params=missing, timeout=timeout)


def initialize_collection(settings: Settings) -> None:
    name = settings.milvus_collection
    timeout = settings.upstream_timeout_seconds
    client = MilvusClient(**connection_options(settings))
    try:
        if client.has_collection(name, timeout=timeout):
            _validate_collection(client.describe_collection(name, timeout=timeout), settings)
        else:
            client.create_collection(name, schema=_collection_schema(settings), consistency_level="Strong", timeout=timeout)
        _ensure_indexes(client, name, timeout)
        client.load_collection(name, timeout=timeout)
    finally:
        client.close()


class MilvusIndex:
    def __init__(self, settings: Settings) -> None:
        self.collection = settings.milvus_collection
        self.timeout = settings.upstream_timeout_seconds
        self.options = connection_options(settings)
        self.dense_top_k = settings.retrieval_dense_top_k
        self.bm25_top_k = settings.retrieval_bm25_top_k
        self.fusion_top_k = settings.retrieval_fusion_top_k
        self._client: AsyncMilvusClient | None = None

    @property
    def client(self) -> AsyncMilvusClient:
        if self._client is None:
            self._client = AsyncMilvusClient(**self.options)
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()

    async def check_connection(self) -> None:
        try:
            async with asyncio.timeout(self.timeout):
                state = await self.client.get_load_state(self.collection, timeout=self.timeout)
        except MILVUS_OPERATION_ERRORS:
            raise RuntimeError("无法访问 Milvus 集合，请检查连接配置并执行 Milvus 初始化。") from None
        if state.get("state") != LoadState.Loaded:
            raise RuntimeError("Milvus 集合尚未加载，请执行 Milvus 初始化。")

    async def upsert(self, knowledge_id: int, category: str, text: str, vector: list[float]) -> None:
        entity = {ID_FIELD: knowledge_id, CATEGORY_FIELD: category, TEXT_FIELD: text, DENSE_FIELD: vector}
        try:
            result = await self.client.upsert(self.collection, data=entity, timeout=self.timeout)
            if result.get("upsert_count") != 1:
                raise UpstreamError("Milvus 未确认索引写入。", retryable=True)
            # A strong read waits for the write to be visible before PostgreSQL publishes indexed.
            rows = await self.client.get(
                self.collection,
                ids=[knowledge_id],
                output_fields=[ID_FIELD],
                consistency_level="Strong",
                timeout=self.timeout,
            )
        except MILVUS_OPERATION_ERRORS as error:
            code = _error_code(error)
            if code in MILVUS_PARAMETER_ERROR_CODES:
                raise UpstreamError("Milvus 拒绝了索引写入参数。", retryable=False) from error
            raise UpstreamError(
                "Milvus 索引写入或可见性检查失败。", retryable=code not in MILVUS_PERMANENT_ERROR_CODES
            ) from error

        if len(rows) != 1 or rows[0].get(ID_FIELD) != knowledge_id:
            raise UpstreamError("Milvus 索引尚未达到可查询状态。", retryable=True)

    async def hybrid_search(
        self,
        vector: list[float],
        query: str,
        category: str | None,
        *,
        dense_top_k: int | None = None,
        bm25_top_k: int | None = None,
        fusion_top_k: int | None = None,
    ) -> list[int]:
        filters = {}
        if category is not None:
            filters = {"expr": f"{CATEGORY_FIELD} == {{category}}", "expr_params": {"category": category}}
        searches = [
            AnnSearchRequest(
                [vector], DENSE_FIELD, {"metric_type": DENSE_METRIC}, dense_top_k or self.dense_top_k, **filters
            ),
            AnnSearchRequest(
                [query], SPARSE_FIELD, {"metric_type": SPARSE_METRIC}, bm25_top_k or self.bm25_top_k, **filters
            ),
        ]
        try:
            results = await self.client.hybrid_search(
                self.collection,
                reqs=searches,
                ranker=RRFRanker(),
                limit=fusion_top_k or self.fusion_top_k,
                consistency_level="Strong",
                timeout=self.timeout,
            )
        except MILVUS_OPERATION_ERRORS as error:
            if dense_top_k is bm25_top_k is fusion_top_k is None:
                raise UpstreamError(
                    "Milvus 混合召回失败。", retryable=_error_code(error) not in MILVUS_PERMANENT_ERROR_CODES
                ) from error
            raise _recall_error(error, "混合") from error
        return [hit[ID_FIELD] for hit in results[0]] if results else []

    async def _single_search(
        self,
        data: str | list[float],
        category: str | None,
        limit: int,
        *,
        field: str,
        metric: str,
        label: str,
    ) -> list[int]:
        filters = {}
        if category is not None:
            filters = {
                "filter": f"{CATEGORY_FIELD} == {{category}}",
                "filter_params": {"category": category},
            }
        try:
            results = await self.client.search(
                self.collection,
                data=[data],
                anns_field=field,
                search_params={"metric_type": metric},
                limit=limit,
                consistency_level="Strong",
                timeout=self.timeout,
                **filters,
            )
        except MILVUS_OPERATION_ERRORS as error:
            raise _recall_error(error, label) from error
        return [hit[ID_FIELD] for hit in results[0]] if results else []

    async def bm25_search(self, query: str, category: str | None, limit: int) -> list[int]:
        return await self._single_search(query, category, limit, field=SPARSE_FIELD, metric=SPARSE_METRIC, label="BM25")

    async def dense_search(self, vector: list[float], category: str | None, limit: int) -> list[int]:
        return await self._single_search(vector, category, limit, field=DENSE_FIELD, metric=DENSE_METRIC, label="向量")
