from pydantic import AnyHttpUrl, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

MILVUS_VARCHAR_MAX_BYTES = 65_535
BGE_M3_TEXT_MAX_BYTES = 8_000


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", hide_input_in_errors=True
    )

    database_url: str
    milvus_uri: AnyHttpUrl = AnyHttpUrl("http://127.0.0.1:19530")
    milvus_db_name: str = Field(default="default", min_length=1)
    milvus_token: SecretStr | None = None
    milvus_collection: str = Field(default="knowledge_chunks", pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,254}$")
    siliconflow_base_url: AnyHttpUrl = AnyHttpUrl("https://api.siliconflow.cn/v1")
    siliconflow_api_key: SecretStr | None = None
    upstream_timeout_seconds: float = Field(default=10, gt=0, allow_inf_nan=False)
    worker_attempt_timeout_seconds: float = Field(default=30, gt=0, allow_inf_nan=False)
    worker_lease_seconds: float = Field(default=60, gt=0, allow_inf_nan=False)
    worker_poll_seconds: float = Field(default=1, gt=0, allow_inf_nan=False)
    worker_max_attempts: int = Field(default=3, ge=1)
    worker_retry_delay_seconds: float = Field(default=5, gt=0, allow_inf_nan=False)
    evaluation_enabled: bool = False
    evaluation_code_version: str | None = None
    retrieval_dense_top_k: int = Field(default=50, ge=1, le=16_384)
    retrieval_bm25_top_k: int = Field(default=50, ge=1, le=16_384)
    retrieval_fusion_top_k: int = Field(default=50, ge=1, le=16_384)
    retrieval_rerank_top_k: int = Field(default=10, ge=1, le=16_384)
    knowledge_category_max_bytes: int = Field(default=256, ge=1, le=MILVUS_VARCHAR_MAX_BYTES)
    knowledge_question_max_bytes: int = Field(default=2_000, ge=1, le=BGE_M3_TEXT_MAX_BYTES)
    knowledge_answer_max_bytes: int = Field(default=6_000, ge=1, le=BGE_M3_TEXT_MAX_BYTES)
    knowledge_text_max_bytes: int = Field(default=BGE_M3_TEXT_MAX_BYTES, ge=15, le=BGE_M3_TEXT_MAX_BYTES)

    @model_validator(mode="after")
    def validate_worker_budget(self) -> "Settings":
        if self.worker_attempt_timeout_seconds >= self.worker_lease_seconds:
            raise ValueError("WORKER_ATTEMPT_TIMEOUT_SECONDS must be shorter than WORKER_LEASE_SECONDS")
        return self

    @field_validator("database_url")
    @classmethod
    def require_async_postgresql(cls, value: str) -> str:
        try:
            url = make_url(value)
        except ArgumentError:
            raise ValueError("DATABASE_URL 必须是 PostgreSQL 连接地址") from None
        if url.drivername != "postgresql+asyncpg" or not url.database:
            raise ValueError("DATABASE_URL 必须使用 postgresql+asyncpg 并指定数据库")
        return value
