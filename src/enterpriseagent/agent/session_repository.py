"""轻量 SessionSnapshot 持久化仓库：内存与 PostgreSQL 实现。"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from enterpriseagent.agent.session import SessionSnapshot

SESSION_TABLE_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS agent_sessions (
        session_id TEXT PRIMARY KEY,
        owner_employee_id TEXT NOT NULL,
        mode TEXT NOT NULL,
        snapshot JSONB NOT NULL,
        created_at TIMESTAMPTZ NOT NULL,
        last_accessed_at TIMESTAMPTZ NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_agent_sessions_owner
    ON agent_sessions (owner_employee_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_agent_sessions_last_accessed
    ON agent_sessions (last_accessed_at)
    """,
)


logger = logging.getLogger(__name__)


class SessionRepositoryError(RuntimeError):
    """SessionRepository 持久化错误。"""


class SessionRepositoryConfigurationError(ValueError):
    """SessionRepository 配置缺失或非法。"""


class SessionRepository(Protocol):
    """会话快照仓库协议。"""

    def create(self, snapshot: SessionSnapshot) -> None: ...

    def get(self, session_id: str) -> SessionSnapshot | None: ...

    def update(self, snapshot: SessionSnapshot) -> None: ...

    def delete(self, session_id: str) -> None: ...


def _epoch_to_datetime(value: float) -> datetime:
    return datetime.fromtimestamp(float(value), tz=UTC)


class InMemorySessionRepository:
    """进程内 SessionRepository；用于默认/测试/单进程开发。"""

    def __init__(self) -> None:
        import threading

        self._lock = threading.RLock()
        self._snapshots: dict[str, SessionSnapshot] = {}

    def create(self, snapshot: SessionSnapshot) -> None:
        with self._lock:
            if snapshot.session_id in self._snapshots:
                raise SessionRepositoryError("会话已存在")
            self._snapshots[snapshot.session_id] = snapshot.model_copy(deep=True)

    def get(self, session_id: str) -> SessionSnapshot | None:
        with self._lock:
            snapshot = self._snapshots.get(session_id)
            return snapshot.model_copy(deep=True) if snapshot is not None else None

    def update(self, snapshot: SessionSnapshot) -> None:
        with self._lock:
            if snapshot.session_id not in self._snapshots:
                raise SessionRepositoryError("会话不存在，无法更新")
            self._snapshots[snapshot.session_id] = snapshot.model_copy(deep=True)

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._snapshots.pop(session_id, None)

    def delete_expired(self, cutoff: float) -> int:
        with self._lock:
            expired = [
                session_id
                for session_id, snapshot in self._snapshots.items()
                if snapshot.last_accessed_at < cutoff
            ]
            for session_id in expired:
                self._snapshots.pop(session_id, None)
            return len(expired)


class PostgresSessionRepository:
    """PostgreSQL SessionRepository，复用 psycopg ConnectionPool。"""

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def setup(self) -> None:
        with self._pool.connection() as conn, conn.cursor() as cursor:
            for statement in SESSION_TABLE_STATEMENTS:
                cursor.execute(statement)

    def _write(self, snapshot: SessionSnapshot, *, insert: bool) -> None:
        from psycopg.types.json import Jsonb

        payload = Jsonb(snapshot.model_dump(mode="json"))
        created_at = _epoch_to_datetime(snapshot.created_at)
        last_accessed_at = _epoch_to_datetime(snapshot.last_accessed_at)
        try:
            with self._pool.connection() as conn, conn.cursor() as cursor:
                if insert:
                    cursor.execute(
                        "INSERT INTO agent_sessions "
                        "(session_id, owner_employee_id, mode, snapshot, "
                        "created_at, last_accessed_at) "
                        "VALUES (%s, %s, %s, %s, %s, %s)",
                        (
                            snapshot.session_id,
                            snapshot.owner_employee_id,
                            snapshot.mode,
                            payload,
                            created_at,
                            last_accessed_at,
                        ),
                    )
                else:
                    cursor.execute(
                        "UPDATE agent_sessions SET owner_employee_id = %s, "
                        "mode = %s, snapshot = %s, created_at = %s, "
                        "last_accessed_at = %s WHERE session_id = %s",
                        (
                            snapshot.owner_employee_id,
                            snapshot.mode,
                            payload,
                            created_at,
                            last_accessed_at,
                            snapshot.session_id,
                        ),
                    )
                    if cursor.rowcount == 0:
                        raise SessionRepositoryError("会话不存在，无法更新")
        except SessionRepositoryError:
            raise
        except Exception as error:
            raise SessionRepositoryError("SessionRepository 写入失败") from error

    def create(self, snapshot: SessionSnapshot) -> None:
        try:
            self._write(snapshot, insert=True)
        except SessionRepositoryError as error:
            raise SessionRepositoryError("会话创建失败") from error

    def update(self, snapshot: SessionSnapshot) -> None:
        self._write(snapshot, insert=False)

    def get(self, session_id: str) -> SessionSnapshot | None:
        from psycopg.rows import dict_row

        try:
            with self._pool.connection() as conn, conn.cursor(
                row_factory=dict_row
            ) as cursor:
                cursor.execute(
                    "SELECT snapshot FROM agent_sessions WHERE session_id = %s",
                    (session_id,),
                )
                row = cursor.fetchone()
        except Exception as error:
            raise SessionRepositoryError("SessionRepository 读取失败") from error
        if row is None:
            return None
        raw = row["snapshot"]
        if isinstance(raw, str):
            raw = json.loads(raw)
        try:
            return SessionSnapshot.model_validate(raw)
        except Exception as error:
            raise SessionRepositoryError("会话快照格式非法") from error

    def delete(self, session_id: str) -> None:
        try:
            with self._pool.connection() as conn, conn.cursor() as cursor:
                cursor.execute(
                    "DELETE FROM agent_sessions WHERE session_id = %s",
                    (session_id,),
                )
        except Exception as error:
            raise SessionRepositoryError("SessionRepository 删除失败") from error

    def delete_expired(self, cutoff: float) -> int:
        try:
            with self._pool.connection() as conn, conn.cursor() as cursor:
                cursor.execute(
                    "DELETE FROM agent_sessions WHERE last_accessed_at < %s",
                    (_epoch_to_datetime(cutoff),),
                )
                return int(cursor.rowcount or 0)
        except Exception as error:
            raise SessionRepositoryError("SessionRepository 过期清理失败") from error


@dataclass
class SessionRepositoryResource:
    """应用生命周期持有的 SessionRepository 与底层连接资源。"""

    backend: str
    repository: SessionRepository | None = None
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


def create_postgres_session_repository(
    dsn: str,
    *,
    min_size: int = 1,
    max_size: int = 10,
    pool_factory: Callable[..., Any] | None = None,
) -> SessionRepositoryResource:
    if not isinstance(dsn, str) or not dsn.strip():
        raise SessionRepositoryConfigurationError("POSTGRES_DSN 未配置")
    if min_size < 1 or max_size < min_size:
        raise SessionRepositoryConfigurationError(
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
        repository = PostgresSessionRepository(pool)
    except Exception:
        close = getattr(pool, "close", None)
        if callable(close):
            try:
                close()
            except Exception as close_error:  # noqa: BLE001 - 清理失败不掩盖初始化异常
                logger.warning(
                    "session_repository_pool_close_failed category=%s",
                    type(close_error).__name__,
                )
        raise
    return SessionRepositoryResource(
        backend="postgres",
        repository=repository,
        pool=pool,
    )


def open_session_repository(
    settings: Any,
    *,
    pool_factory: Callable[..., Any] | None = None,
) -> SessionRepositoryResource:
    backend = str(
        getattr(settings, "agent_session_repository_backend", "memory")
    ).strip().lower()
    if backend == "memory":
        return SessionRepositoryResource(
            backend="memory",
            repository=InMemorySessionRepository(),
        )
    if backend == "postgres":
        raw_dsn = getattr(settings, "postgres_dsn", None)
        if raw_dsn is None:
            raise SessionRepositoryConfigurationError("POSTGRES_DSN 未配置")
        dsn = (
            raw_dsn.get_secret_value()
            if hasattr(raw_dsn, "get_secret_value")
            else str(raw_dsn)
        )
        min_size = int(getattr(settings, "postgres_pool_min_size", 1))
        max_size = int(getattr(settings, "postgres_pool_max_size", 10))
        return create_postgres_session_repository(
            dsn,
            min_size=min_size,
            max_size=max_size,
            pool_factory=pool_factory,
        )
    raise SessionRepositoryConfigurationError(
        f"不支持的 AGENT_SESSION_REPOSITORY_BACKEND：{backend}"
    )


def initialize_session_repository(resource: SessionRepositoryResource) -> None:
    """显式初始化 PostgreSQL 会话表（独立于普通 API 请求）。"""

    if resource.backend != "postgres" or resource.repository is None:
        raise SessionRepositoryConfigurationError(
            "只有 postgres SessionRepository 需要初始化"
        )
    setup = getattr(resource.repository, "setup", None)
    if not callable(setup):
        raise SessionRepositoryConfigurationError("SessionRepository 不支持 setup")
    setup()
