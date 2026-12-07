from pymilvus import AnnSearchRequest, AsyncMilvusClient, DataType, Function, FunctionType, MilvusClient, RRFRanker
from pymilvus.exceptions import DataNotMatchException, DataTypeNotMatchException, MilvusException, ParamError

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
MILVUS_PARAMETER_ERROR_CODES = {1100, 1101, 1102}


def connection_options(settings: Settings) -> dict:
    return {
        "uri": str(settings.milvus_uri),
        "db_name": settings.milvus_db_name,
        "token": settings.milvus_token.get_secret_value() if settings.milvus_token else "",
        "timeout": settings.upstream_timeout_seconds,
    }


def initialize_collection(settings: Settings) -> None:
    name = settings.milvus_collection
    timeout = settings.upstream_timeout_seconds
    client = MilvusClient(**connection_options(settings))
    try:
        if not client.has_collection(name, timeout=timeout):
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
            indexes = MilvusClient.prepare_index_params()
            indexes.add_index(DENSE_FIELD, index_type="AUTOINDEX", metric_type=DENSE_METRIC)
            indexes.add_index(SPARSE_FIELD, index_type="SPARSE_INVERTED_INDEX", metric_type=SPARSE_METRIC)
            client.create_collection(
                name, schema=schema, index_params=indexes, consistency_level="Strong", timeout=timeout
            )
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
        except MilvusException as error:
            if isinstance(error, (ParamError, DataNotMatchException, DataTypeNotMatchException)) or (
                error.code in MILVUS_PARAMETER_ERROR_CODES
            ):
                raise UpstreamError("Milvus 拒绝了索引写入参数。", retryable=False) from error
            raise UpstreamError("Milvus 索引写入或可见性检查失败。", retryable=True) from error

        if len(rows) != 1 or rows[0].get(ID_FIELD) != knowledge_id:
            raise UpstreamError("Milvus 索引尚未达到可查询状态。", retryable=True)

    async def hybrid_search(self, vector: list[float], query: str, category: str | None) -> list[int]:
        filters = {}
        if category is not None:
            filters = {"expr": f"{CATEGORY_FIELD} == {{category}}", "expr_params": {"category": category}}
        searches = [
            AnnSearchRequest([vector], DENSE_FIELD, {"metric_type": DENSE_METRIC}, self.dense_top_k, **filters),
            AnnSearchRequest([query], SPARSE_FIELD, {"metric_type": SPARSE_METRIC}, self.bm25_top_k, **filters),
        ]
        try:
            results = await self.client.hybrid_search(
                self.collection,
                reqs=searches,
                ranker=RRFRanker(),
                limit=self.fusion_top_k,
                consistency_level="Strong",
                timeout=self.timeout,
            )
        except MilvusException as error:
            raise UpstreamError("Milvus 混合召回失败。", retryable=True) from error
        return [hit[ID_FIELD] for hit in results[0]] if results else []
