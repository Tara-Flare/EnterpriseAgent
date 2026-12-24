"""ExecutionRecord 持久化仓库：内存与 PostgreSQL 实现。"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

EXECUTION_TABLE_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS agent_executions (
        execution_id TEXT PRIMARY KEY,
        session_id TEXT NULL,
        owner_employee_id TEXT NOT NULL,
        thread_id TEXT NOT NULL UNIQUE,
        execution_status TEXT NOT NULL,
        agent_status TEXT NULL,
        request_id TEXT NULL,
        error_summary TEXT NULL,
        confirmation_prompt TEXT NULL,
        session_committed BOOLEAN NOT NULL DEFAULT FALSE,
        identity_fingerprint TEXT NULL,
        created_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_agent_executions_owner
    ON agent_executions (owner_employee_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_agent_executions_session
    ON agent_executions (session_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_agent_executions_updated
    ON agent_executions (updated_at)
    """,
)


logger = logging.getLogger(__name__)


class ExecutionStatus(StrEnum):
    RUNNING = "running"
    WAITING_CONFIRMATION = "waiting_confirmation"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ExecutionRecord(BaseModel):
    """单轮 Execution 持久化元数据；不保存运行时客户端或密钥。"""

    model_config = ConfigDict(extra="forbid")

    execution_id: str = Field(min_length=1)
    session_id: str | None = None
    owner_employee_id: str = Field(min_length=1)
    thread_id: str = Field(min_length=1)
    execution_status: ExecutionStatus
    agent_status: str | None = None
    request_id: str | None = None
    error_summary: str | None = None
    confirmation_prompt: str | None = None
    session_committed: bool = False
    identity_fingerprint: str | None = None
    created_at: float = Field(ge=0.0)
    updated_at: float = Field(ge=0.0)


class ExecutionRepositoryError(RuntimeError):
    """ExecutionRepository 持久化错误。"""


class ExecutionRepositoryConfigurationError(ValueError):
    """ExecutionRepository 配置缺失或非法。"""


class ExecutionRepository(Protocol):
    def create(self, record: ExecutionRecord) -> None: ...

    def get(self, execution_id: str) -> ExecutionRecord | None: ...

    def update(self, record: ExecutionRecord) -> None: ...

    def delete(self, execution_id: str) -> None: ...


def _epoch_to_datetime(value: float) -> datetime:
    return datetime.fromtimestamp(float(value), tz=UTC)


class InMemoryExecutionRepository:
    """进程内 ExecutionRepository；用于测试与 memory Checkpointer 模式。"""

    def __init__(self) -> None:
        import threading

        self._lock = threading.RLock()
        self._records: dict[str, ExecutionRecord] = {}

    def create(self, record: ExecutionRecord) -> None:
        with self._lock:
            if record.execution_id in self._records:
                raise ExecutionRepositoryError("Execution 已存在")
            if any(
                item.thread_id == record.thread_id
                for item in self._records.values()
            ):
                raise ExecutionRepositoryError("Thread ID 已存在")
            self._records[record.execution_id] = record.model_copy(deep=True)

    def get(self, execution_id: str) -> ExecutionRecord | None:
        with self._lock:
            record = self._records.get(execution_id)
            return record.model_copy(deep=True) if record is not None else None

    def update(self, record: ExecutionRecord) -> None:
        with self._lock:
            if record.execution_id not in self._records:
                raise ExecutionRepositoryError("Execution 不存在，无法更新")
            self._records[record.execution_id] = record.model_copy(deep=True)

    def delete(self, execution_id: str) -> None:
        with self._lock:
            self._records.pop(execution_id, None)


class PostgresExecutionRepository:
    """PostgreSQL ExecutionRepository，复用 psycopg ConnectionPool。"""

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def setup(self) -> None:
        with self._pool.connection() as conn, conn.cursor() as cursor:
            for statement in EXECUTION_TABLE_STATEMENTS:
                cursor.execute(statement)

    @staticmethod
    def _row_values(record: ExecutionRecord) -> tuple[Any, ...]:
        return (
            record.execution_id,
            record.session_id,
            record.owner_employee_id,
            record.thread_id,
            record.execution_status.value,
            record.agent_status,
            record.request_id,
            record.error_summary,
            record.confirmation_prompt,
            record.session_committed,
            record.identity_fingerprint,
            _epoch_to_datetime(record.created_at),
            _epoch_to_datetime(record.updated_at),
        )

    def create(self, record: ExecutionRecord) -> None:
        try:
            with self._pool.connection() as conn, conn.cursor() as cursor:
                cursor.execute(
                    "INSERT INTO agent_executions "
                    "(execution_id, session_id, owner_employee_id, thread_id, "
                    "execution_status, agent_status, request_id, error_summary, "
                    "confirmation_prompt, session_committed, identity_fingerprint, "
                    "created_at, updated_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    self._row_values(record),
                )
        except Exception as error:
            raise ExecutionRepositoryError("Execution 创建失败") from error

    def get(self, execution_id: str) -> ExecutionRecord | None:
        from psycopg.rows import dict_row

        try:
            with self._pool.connection() as conn, conn.cursor(
                row_factory=dict_row
            ) as cursor:
                cursor.execute(
                    "SELECT execution_id, session_id, owner_employee_id, "
                    "thread_id, execution_status, agent_status, request_id, "
                    "error_summary, confirmation_prompt, session_committed, "
                    "identity_fingerprint, created_at, updated_at "
                    "FROM agent_executions WHERE execution_id = %s",
                    (execution_id,),
                )
                row = cursor.fetchone()
        except Exception as error:
            raise ExecutionRepositoryError("Execution 读取失败") from error
        if row is None:
            return None
        data = dict(row)
        if isinstance(data.get("created_at"), datetime):
            data["created_at"] = data["created_at"].timestamp()
        if isinstance(data.get("updated_at"), datetime):
            data["updated_at"] = data["updated_at"].timestamp()
        try:
            return ExecutionRecord.model_validate(data)
        except Exception as error:
            raise ExecutionRepositoryError("Execution 记录格式非法") from error

    def update(self, record: ExecutionRecord) -> None:
        try:
            with self._pool.connection() as conn, conn.cursor() as cursor:
                cursor.execute(
                    "UPDATE agent_executions SET session_id = %s, "
                    "owner_employee_id = %s, thread_id = %s, "
                    "execution_status = %s, agent_status = %s, request_id = %s, "
                    "error_summary = %s, confirmation_prompt = %s, "
                    "session_committed = %s, identity_fingerprint = %s, "
                    "created_at = %s, updated_at = %s "
                    "WHERE execution_id = %s",
                    (
                        record.session_id,
                        record.owner_employee_id,
                        record.thread_id,
                        record.execution_status.value,
                        record.agent_status,
                        record.request_id,
                        record.error_summary,
                        record.confirmation_prompt,
                        record.session_committed,
                        record.identity_fingerprint,
                        _epoch_to_datetime(record.created_at),
                        _epoch_to_datetime(record.updated_at),
                        record.execution_id,
                    ),
                )
                if cursor.rowcount == 0:
                    raise ExecutionRepositoryError("Execution 不存在，无法更新")
        except ExecutionRepositoryError:
            raise
        except Exception as error:
            raise ExecutionRepositoryError("Execution 更新失败") from error

    def delete(self, execution_id: str) -> None:
        try:
            with self._pool.connection() as conn, conn.cursor() as cursor:
                cursor.execute(
                    "DELETE FROM agent_executions WHERE execution_id = %s",
                    (execution_id,),
                )
        except Exception as error:
            raise ExecutionRepositoryError("Execution 删除失败") from error


@dataclass
class ExecutionRepositoryResource:
    """应用生命周期持有的 ExecutionRepository 与连接池资源。"""

    backend: str
    repository: ExecutionRepository | None = None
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


def create_postgres_execution_repository(
    dsn: str,
    *,
    min_size: int = 1,
    max_size: int = 10,
    pool_factory: Callable[..., Any] | None = None,
) -> ExecutionRepositoryResource:
    if not isinstance(dsn, str) or not dsn.strip():
        raise ExecutionRepositoryConfigurationError("POSTGRES_DSN 未配置")
    if min_size < 1 or max_size < min_size:
        raise ExecutionRepositoryConfigurationError(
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
        repository = PostgresExecutionRepository(pool)
    except Exception:
        close = getattr(pool, "close", None)
        if callable(close):
            try:
                close()
            except Exception as close_error:  # noqa: BLE001 - 清理失败不掩盖初始化异常
                logger.warning(
                    "execution_repository_pool_close_failed category=%s",
                    type(close_error).__name__,
                )
        raise
    return ExecutionRepositoryResource(
        backend="postgres",
        repository=repository,
        pool=pool,
    )


def open_execution_repository(
    settings: Any,
    *,
    pool_factory: Callable[..., Any] | None = None,
) -> ExecutionRepositoryResource:
    """按 Checkpointer 后端启用 Execution 持久化；none 时保持兼容关闭。"""

    backend = str(getattr(settings, "agent_checkpoint_backend", "none")).strip().lower()
    if backend == "none":
        return ExecutionRepositoryResource(backend="none", repository=None)
    if backend == "memory":
        return ExecutionRepositoryResource(
            backend="memory",
            repository=InMemoryExecutionRepository(),
        )
    if backend == "postgres":
        raw_dsn = getattr(settings, "postgres_dsn", None)
        if raw_dsn is None:
            raise ExecutionRepositoryConfigurationError("POSTGRES_DSN 未配置")
        dsn = (
            raw_dsn.get_secret_value()
            if hasattr(raw_dsn, "get_secret_value")
            else str(raw_dsn)
        )
        min_size = int(getattr(settings, "postgres_pool_min_size", 1))
        max_size = int(getattr(settings, "postgres_pool_max_size", 10))
        return create_postgres_execution_repository(
            dsn,
            min_size=min_size,
            max_size=max_size,
            pool_factory=pool_factory,
        )
    raise ExecutionRepositoryConfigurationError(
        f"不支持的 Execution Repository 后端：{backend}"
    )


def initialize_execution_repository(resource: ExecutionRepositoryResource) -> None:
    """显式初始化 PostgreSQL Execution 表（独立于普通 API 请求）。"""

    if resource.backend != "postgres" or resource.repository is None:
        raise ExecutionRepositoryConfigurationError(
            "只有 postgres ExecutionRepository 需要初始化"
        )
    setup = getattr(resource.repository, "setup", None)
    if not callable(setup):
        raise ExecutionRepositoryConfigurationError("ExecutionRepository 不支持 setup")
    setup()
