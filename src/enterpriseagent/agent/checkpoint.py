"""Agentic Graph Checkpointer 构建、序列化白名单与生命周期管理。"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

# 显式允许 AgenticState 中实际出现的 Pydantic/Enum 类型，
# 避免 LangGraph 未来版本默认阻止未注册 msgpack 类型。
AGENTIC_STATE_ALLOWED_MSGPACK_MODULES: tuple[tuple[str, str], ...] = (
    ("enterpriseagent.schemas.llm", "ChatRole"),
    ("enterpriseagent.schemas.llm", "ChatMessage"),
    ("enterpriseagent.schemas.llm", "ToolCall"),
    ("enterpriseagent.schemas.chunk", "Chunk"),
    ("enterpriseagent.schemas.chunk", "ChunkStrategy"),
    ("enterpriseagent.schemas.company", "Role"),
    ("enterpriseagent.schemas.document", "DocumentStatus"),
    ("enterpriseagent.rag.schemas", "CitationRef"),
    ("enterpriseagent.schemas.agent", "AgentIntent"),
    ("enterpriseagent.schemas.agent", "AgentStatus"),
    ("enterpriseagent.schemas.agent", "ToolName"),
    ("enterpriseagent.schemas.agent", "BusinessEvidenceRef"),
)


logger = logging.getLogger(__name__)


class CheckpointerConfigurationError(ValueError):
    """Checkpointer 配置缺失或非法。"""


@dataclass
class CheckpointerResource:
    """应用生命周期持有的 Checkpointer 及其底层连接资源。"""

    backend: str
    saver: BaseCheckpointSaver | None = None
    pool: Any | None = None
    closed: bool = False

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.pool is not None:
            close = getattr(self.pool, "close", None)
            if callable(close):
                close()
            self.pool = None


def build_agentic_serializer() -> JsonPlusSerializer:
    """构建带显式类型白名单的 Checkpoint 序列化器。"""

    return JsonPlusSerializer(
        allowed_msgpack_modules=list(AGENTIC_STATE_ALLOWED_MSGPACK_MODULES)
    )


def create_memory_checkpointer() -> InMemorySaver:
    """创建进程内 InMemorySaver；仅用于单进程/测试/开发。"""

    return InMemorySaver(serde=build_agentic_serializer())


def build_postgres_checkpointer(pool: Any) -> BaseCheckpointSaver:
    """从已创建的 psycopg ConnectionPool 构建 PostgresSaver。"""

    from langgraph.checkpoint.postgres import PostgresSaver

    return PostgresSaver(pool, serde=build_agentic_serializer())


def create_postgres_checkpointer(
    dsn: str,
    *,
    min_size: int = 1,
    max_size: int = 10,
    pool_factory: Callable[..., Any] | None = None,
) -> CheckpointerResource:
    """创建 PostgreSQL Checkpointer 与连接池资源。

    这里只创建连接资源，不执行建表/迁移；初始化由
    ``initialize_checkpointer()`` 或独立脚本显式完成。
    """

    if not isinstance(dsn, str) or not dsn.strip():
        raise CheckpointerConfigurationError("POSTGRES_DSN 未配置")
    if min_size < 1 or max_size < min_size:
        raise CheckpointerConfigurationError(
            "POSTGRES_POOL_MIN_SIZE/MAX_SIZE 配置非法"
        )
    if pool_factory is not None:
        pool = pool_factory(
            conninfo=dsn,
            min_size=min_size,
            max_size=max_size,
            open=True,
        )
    else:
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(
            conninfo=dsn,
            min_size=min_size,
            max_size=max_size,
            open=True,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
        )
    try:
        saver = build_postgres_checkpointer(pool)
    except Exception:
        close = getattr(pool, "close", None)
        if callable(close):
            try:
                close()
            except Exception as close_error:  # noqa: BLE001 - 清理失败不掩盖初始化异常
                logger.warning(
                    "checkpointer_pool_close_failed category=%s",
                    type(close_error).__name__,
                )
        raise
    return CheckpointerResource(
        backend="postgres",
        saver=saver,
        pool=pool,
    )


def open_agent_checkpointer(
    settings: Any,
    *,
    pool_factory: Callable[..., Any] | None = None,
) -> CheckpointerResource:
    """按配置打开应用生命周期 Checkpointer；默认 none 不建立连接。"""

    backend = str(getattr(settings, "agent_checkpoint_backend", "none")).strip().lower()
    if backend == "none":
        return CheckpointerResource(backend="none", saver=None)
    if backend == "memory":
        return CheckpointerResource(
            backend="memory",
            saver=create_memory_checkpointer(),
        )
    if backend == "postgres":
        raw_dsn = getattr(settings, "postgres_dsn", None)
        if raw_dsn is None:
            raise CheckpointerConfigurationError("POSTGRES_DSN 未配置")
        dsn = (
            raw_dsn.get_secret_value()
            if hasattr(raw_dsn, "get_secret_value")
            else str(raw_dsn)
        )
        min_size = int(getattr(settings, "postgres_pool_min_size", 1))
        max_size = int(getattr(settings, "postgres_pool_max_size", 10))
        return create_postgres_checkpointer(
            dsn,
            min_size=min_size,
            max_size=max_size,
            pool_factory=pool_factory,
        )
    raise CheckpointerConfigurationError(
        f"不支持的 AGENT_CHECKPOINT_BACKEND：{backend}"
    )


def initialize_checkpointer(resource: CheckpointerResource) -> None:
    """显式初始化 PostgreSQL Checkpoint 表与迁移（独立于普通请求）。"""

    if resource.backend != "postgres" or resource.saver is None:
        raise CheckpointerConfigurationError("只有 postgres Checkpointer 需要初始化")
    setup = getattr(resource.saver, "setup", None)
    if not callable(setup):
        raise CheckpointerConfigurationError("PostgresSaver 不支持 setup")
    setup()
