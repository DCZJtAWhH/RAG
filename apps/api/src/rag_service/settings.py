from pydantic import Field, field_validator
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
    knowledge_category_max_bytes: int = Field(default=256, ge=1, le=MILVUS_VARCHAR_MAX_BYTES)
    knowledge_question_max_bytes: int = Field(default=2_000, ge=1, le=BGE_M3_TEXT_MAX_BYTES)
    knowledge_answer_max_bytes: int = Field(default=6_000, ge=1, le=BGE_M3_TEXT_MAX_BYTES)
    knowledge_text_max_bytes: int = Field(default=BGE_M3_TEXT_MAX_BYTES, ge=15, le=BGE_M3_TEXT_MAX_BYTES)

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
