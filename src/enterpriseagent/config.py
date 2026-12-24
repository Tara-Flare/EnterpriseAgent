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
    llm_context_window: int = Field(default=131072, ge=1)
    llm_output_reserve_tokens: int = Field(default=4096, ge=0)
    llm_input_safety_margin_tokens: int = Field(default=1024, ge=0)
    llm_input_budget_tokens: int | None = Field(default=None, gt=0)
    llm_history_token_budget: int = Field(default=4096, gt=0)
    llm_json_mode: bool = False
    adaptive_rag_mode: str = "naive"
    knowledge_source: str = "markdown"
    docling_collection_name: str = "enterprise_chunks_docling_v1"
    docling_chunk_files: str = ""
    retrieval_document_ids: str = ""
    retrieval_source_formats: str = ""
    retrieval_source_file_ids: str = ""
    enable_evidence_termination: bool = False
    enable_evidence_verifier: bool = False
    enable_planning_optimization: bool = False
    enable_context_resolution: bool = False
    api_tokens: str = ""
    api_max_sessions: int = Field(default=256, ge=1)
    api_session_idle_ttl_seconds: float = Field(default=1800.0, gt=0.0)
    citation_preview_ttl_seconds: float = Field(default=3600.0, gt=0.0)
    citation_preview_max_entries: int = Field(default=2048, ge=1)
    request_timeout_seconds: float = Field(default=90.0, gt=0.0)
    sse_heartbeat_seconds: float = Field(default=15.0, gt=0.0)
    sse_queue_max_size: int = Field(default=64, ge=1)
    agent_checkpoint_backend: str = "none"
    agent_session_repository_backend: str = "memory"
    postgres_dsn: SecretStr | None = None
    postgres_pool_min_size: int = Field(default=1, ge=1)
    postgres_pool_max_size: int = Field(default=10, ge=1)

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

    @field_validator(
        "postgres_dsn",
        "dashscope_api_key",
        "rerank_api_key",
        "mysql_init_password",
        "mysql_app_password",
        mode="before",
    )
    @classmethod
    def normalize_blank_optional_secret(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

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

    @field_validator("knowledge_source")
    @classmethod
    def validate_knowledge_source(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"markdown", "docling", "markdown+docling"}:
            raise ValueError(
                "KNOWLEDGE_SOURCE 必须是 markdown、docling 或 markdown+docling"
            )
        return normalized

    @field_validator("docling_collection_name")
    @classmethod
    def validate_docling_collection_name(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("DOCLING_COLLECTION_NAME 不能为空")
        return normalized

    @field_validator(
        "docling_chunk_files",
        "retrieval_document_ids",
        "retrieval_source_formats",
        "retrieval_source_file_ids",
    )
    @classmethod
    def validate_optional_csv(cls, value: str) -> str:
        return value.strip()

    @field_validator("agent_checkpoint_backend")
    @classmethod
    def validate_agent_checkpoint_backend(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"none", "memory", "postgres"}:
            raise ValueError(
                "AGENT_CHECKPOINT_BACKEND 必须是 none、memory 或 postgres"
            )
        return normalized

    @field_validator("agent_session_repository_backend")
    @classmethod
    def validate_agent_session_repository_backend(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"memory", "postgres"}:
            raise ValueError(
                "AGENT_SESSION_REPOSITORY_BACKEND 必须是 memory 或 postgres"
            )
        return normalized

    @field_validator("embedding_model")
    @classmethod
    def validate_embedding_model(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("EMBEDDING_MODEL 不能为空")
        return value

    @field_validator("dashscope_base_url")
    @classmethod
    def validate_dashscope_base_url(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        normalized = value.strip()
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("DASHSCOPE_BASE_URL 必须是 http 或 https 地址")
        return normalized.rstrip("/")

    @field_validator("rerank_model")
    @classmethod
    def validate_rerank_model(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("RERANK_MODEL 不能为空")
        return value

    @field_validator("rerank_base_url")
    @classmethod
    def validate_rerank_base_url(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        normalized = value.strip()
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("RERANK_BASE_URL 必须是 http 或 https 地址")
        return normalized.rstrip("/")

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
