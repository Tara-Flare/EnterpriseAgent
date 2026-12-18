"""运行时配置。

配置采用按需加载：模块导入时不会读取 `.env`，只有显式调用
`get_settings()`（或访问兼容属性 `settings`）时才构造 `Settings`。
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置，字段默认从环境变量或 `.env` 读取。"""

    llm_api_key: SecretStr
    llm_base_url: str
    llm_model: str
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_timeout: float = Field(default=60.0, gt=0.0)
    llm_max_retries: int = Field(default=2, ge=0)
    llm_max_tokens: int | None = Field(default=None, gt=0)
    llm_json_mode: bool = False
    adaptive_rag_mode: str = "naive"
    enable_evidence_termination: bool = False
    enable_evidence_verifier: bool = False
    enable_planning_optimization: bool = False
    enable_context_resolution: bool = False
    api_tokens: str = ""
    api_max_sessions: int = Field(default=256, ge=1)
    api_session_idle_ttl_seconds: float = Field(default=1800.0, gt=0.0)

    dashscope_api_key: SecretStr | None = None
    dashscope_base_url: str | None = None
    embedding_model: str = "text-embedding-v4"
    embedding_dimension: int = Field(default=1024, gt=0)
    embedding_batch_size: int = Field(default=10, ge=1, le=10)

    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_timeout: float = Field(default=30.0, gt=0.0)

    dense_top_k: int = Field(default=20, ge=1, le=100)
    bm25_top_k: int = Field(default=20, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1)
    fused_top_k: int = Field(default=20, ge=1, le=100)
    final_top_k: int = Field(default=5, ge=1, le=100)
    use_reranker: bool = True
    rag_max_context_chars: int = Field(default=6000, ge=0)

    rerank_api_key: SecretStr | None = None
    rerank_base_url: str | None = None
    rerank_model: str = "qwen3-rerank"
    rerank_timeout: float = Field(default=30.0, gt=0.0)
    rerank_max_retries: int = Field(default=2, ge=0)

    mysql_host: str = "127.0.0.1"
    mysql_port: int = Field(default=3306, ge=1, le=65535)
    mysql_database: str = Field(default="enterpriseagent", pattern=r"^[A-Za-z0-9_]+$")
    mysql_init_user: str = Field(default="root", pattern=r"^[A-Za-z0-9_]+$")
    mysql_init_password: SecretStr | None = None
    mysql_app_user: str = Field(
        default="enterpriseagent_app", pattern=r"^[A-Za-z0-9_]+$"
    )
    mysql_app_password: SecretStr | None = None
    mysql_connect_timeout: float = Field(default=10.0, gt=0.0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("llm_base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("LLM_BASE_URL 必须是 http 或 https 地址")
        return value.rstrip("/")

    @field_validator("llm_model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("LLM_MODEL 不能为空")
        return value

    @field_validator("adaptive_rag_mode")
    @classmethod
    def validate_adaptive_rag_mode(cls, value: str) -> str:
        if value not in {"naive", "advanced"}:
            raise ValueError("ADAPTIVE_RAG_MODE 必须是 naive 或 advanced")
        return value

    @field_validator("embedding_model")
    @classmethod
    def validate_embedding_model(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("EMBEDDING_MODEL 不能为空")
        return value

    @field_validator("dashscope_base_url")
    @classmethod
    def validate_dashscope_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.startswith(("http://", "https://")):
            raise ValueError("DASHSCOPE_BASE_URL 必须是 http 或 https 地址")
        return value.rstrip("/")

    @field_validator("rerank_model")
    @classmethod
    def validate_rerank_model(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("RERANK_MODEL 不能为空")
        return value

    @field_validator("rerank_base_url")
    @classmethod
    def validate_rerank_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.startswith(("http://", "https://")):
            raise ValueError("RERANK_BASE_URL 必须是 http 或 https 地址")
        return value.rstrip("/")

    @field_validator("mysql_host")
    @classmethod
    def validate_mysql_host(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("MYSQL_HOST 不能为空")
        return value.strip()

    @field_validator("qdrant_url")
    @classmethod
    def validate_qdrant_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("QDRANT_URL 必须是 http 或 https 地址")
        return value.rstrip("/")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """按需加载并缓存配置，避免模块导入阶段读取环境变量。"""

    return Settings()  # type: ignore[call-arg]


def __getattr__(name: str) -> Settings:
    """兼容旧的 `from enterpriseagent.config import settings` 写法。"""

    if name == "settings":
        return get_settings()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
