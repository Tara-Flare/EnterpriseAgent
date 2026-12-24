"""多轮会话管理：随机 ID、所有者绑定、TTL、容量与串行锁。

会话可持久化到 SessionRepository；本阶段仅在单 Worker 进程内使用
threading.Lock/busy 标记串行化，不提供多 Worker 分布式并发控制。
"""

from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from enterpriseagent.agent.session import SessionSnapshot
from enterpriseagent.agent.session_repository import SessionRepository
from enterpriseagent.api.schemas import ModeName

DEFAULT_MAX_SESSIONS = 256
DEFAULT_SESSION_IDLE_TTL_SECONDS = 1800.0


class SessionError(Exception):
    """会话领域异常基类。"""


class SessionNotFoundError(SessionError):
    """会话不存在或已过期。"""


class SessionAccessDeniedError(SessionError):
    """会话不属于当前可信员工。"""


class SessionLimitError(SessionError):
    """会话容量已满且无法回收。"""


class SessionBusyError(SessionError):
    """会话正在处理消息，暂不可删除或回收。"""


@dataclass
class SessionRecord:
    session_id: str
    owner_employee_id: str
    mode: ModeName
    chat_session: Any
    created_at: float
    last_accessed_at: float
    busy: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


class SessionManager:
    """受限容量与空闲 TTL 的会话管理器；支持内存缓存与持久化仓库。"""

    def __init__(
        self,
        *,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        idle_ttl_seconds: float = DEFAULT_SESSION_IDLE_TTL_SECONDS,
        clock: Callable[[], float] = time.time,
        token_factory: Callable[[], str] | None = None,
        repository: SessionRepository | None = None,
        session_restorer: Callable[[SessionSnapshot], Any] | None = None,
    ) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions 必须大于 0")
        if idle_ttl_seconds <= 0:
            raise ValueError("idle_ttl_seconds 必须大于 0")
        self.max_sessions = max_sessions
        self.idle_ttl_seconds = float(idle_ttl_seconds)
        self._clock = clock
        self._token_factory = token_factory or (lambda: secrets.token_urlsafe(32))
        self._repository = repository
        self._session_restorer = session_restorer
        self._records: dict[str, SessionRecord] = {}
        self._lock = threading.RLock()

    def _purge_expired_locked(self, now: float) -> int:
        expired = [
            session_id
            for session_id, record in self._records.items()
            if now - record.last_accessed_at > self.idle_ttl_seconds
            and not record.busy
        ]
        for session_id in expired:
            self._records.pop(session_id, None)
        return len(expired)

    def _ensure_capacity_locked(self) -> None:
        if len(self._records) < self.max_sessions:
            return
        candidates = [
            item for item in self._records.values() if not item.busy
        ]
        if not candidates:
            raise SessionLimitError("会话数量已达到上限且均在执行中")
        oldest = min(
            candidates,
            key=lambda item: (item.last_accessed_at, item.created_at),
        )
        self._records.pop(oldest.session_id, None)
        if len(self._records) >= self.max_sessions:
            raise SessionLimitError("会话数量已达到上限")

    def _snapshot_for(self, record: SessionRecord) -> SessionSnapshot | None:
        to_snapshot = getattr(record.chat_session, "to_snapshot", None)
        if not callable(to_snapshot):
            return None
        return to_snapshot(
            session_id=record.session_id,
            owner_employee_id=record.owner_employee_id,
            mode=record.mode.value,
            created_at=record.created_at,
            last_accessed_at=record.last_accessed_at,
        )

    def _persist_record(
        self,
        record: SessionRecord,
        *,
        create: bool = False,
    ) -> None:
        if self._repository is None:
            return
        snapshot = self._snapshot_for(record)
        if snapshot is None:
            return
        if create:
            self._repository.create(snapshot)
        else:
            self._repository.update(snapshot)

    def _restore_record_locked(
        self,
        session_id: str,
        owner_employee_id: str,
        now: float,
    ) -> SessionRecord | None:
        if self._repository is None or self._session_restorer is None:
            return None
        snapshot = self._repository.get(session_id)
        if snapshot is None:
            return None
        if now - snapshot.last_accessed_at > self.idle_ttl_seconds:
            self._repository.delete(session_id)
            return None
        if snapshot.owner_employee_id != owner_employee_id:
            raise SessionAccessDeniedError("无权访问该会话")
        chat_session = self._session_restorer(snapshot)
        self._ensure_capacity_locked()
        record = SessionRecord(
            session_id=snapshot.session_id,
            owner_employee_id=snapshot.owner_employee_id,
            mode=ModeName(snapshot.mode),
            chat_session=chat_session,
            created_at=snapshot.created_at,
            last_accessed_at=snapshot.last_accessed_at,
        )
        self._records[session_id] = record
        return record

    def _lookup_owned_locked(
        self,
        session_id: str,
        owner_employee_id: str,
        now: float,
    ) -> SessionRecord:
        self._purge_expired_locked(now)
        record = self._records.get(session_id)
        if record is None:
            record = self._restore_record_locked(
                session_id,
                owner_employee_id,
                now,
            )
        if record is None:
            raise SessionNotFoundError("会话不存在或已过期")
        if record.owner_employee_id != owner_employee_id:
            raise SessionAccessDeniedError("无权访问该会话")
        return record

    def purge_expired(self) -> int:
        with self._lock:
            now = self._clock()
            removed = self._purge_expired_locked(now)
            if self._repository is not None:
                delete_expired = getattr(self._repository, "delete_expired", None)
                if callable(delete_expired):
                    removed += int(
                        delete_expired(now - self.idle_ttl_seconds)
                    )
            return removed

    def size(self) -> int:
        with self._lock:
            self._purge_expired_locked(self._clock())
            return len(self._records)

    def create(
        self,
        *,
        owner_employee_id: str,
        mode: ModeName,
        chat_session: Any,
    ) -> SessionRecord:
        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            self._ensure_capacity_locked()
            for _ in range(5):
                session_id = self._token_factory()
                if not session_id or session_id in self._records:
                    continue
                if (
                    self._repository is not None
                    and self._repository.get(session_id) is not None
                ):
                    continue
                break
            else:
                raise SessionLimitError("无法生成唯一会话编号")
            record = SessionRecord(
                session_id=session_id,
                owner_employee_id=owner_employee_id,
                mode=mode,
                chat_session=chat_session,
                created_at=now,
                last_accessed_at=now,
            )
            self._persist_record(record, create=True)
            self._records[session_id] = record
            return record

    def get_owned(self, session_id: str, owner_employee_id: str) -> SessionRecord:
        now = self._clock()
        with self._lock:
            record = self._lookup_owned_locked(
                session_id,
                owner_employee_id,
                now,
            )
            record.last_accessed_at = now
            self._persist_record(record)
            return record

    def acquire_owned(self, session_id: str, owner_employee_id: str) -> SessionRecord:
        """标记会话正在执行，防止并发删除/过期/容量回收复用同一会话。"""

        now = self._clock()
        with self._lock:
            record = self._lookup_owned_locked(
                session_id,
                owner_employee_id,
                now,
            )
            record.busy = True
            record.last_accessed_at = now
            self._persist_record(record)
            return record

    def release_owned(self, session_id: str, owner_employee_id: str) -> None:
        now = self._clock()
        with self._lock:
            record = self._records.get(session_id)
            if record is None or record.owner_employee_id != owner_employee_id:
                return
            record.busy = False
            record.last_accessed_at = now
            self._persist_record(record)

    def touch(self, session_id: str, owner_employee_id: str) -> None:
        now = self._clock()
        with self._lock:
            record = self._records.get(session_id)
            if (
                record is not None
                and record.owner_employee_id == owner_employee_id
                and now - record.last_accessed_at <= self.idle_ttl_seconds
            ):
                record.last_accessed_at = now
                self._persist_record(record)

    def delete_owned(self, session_id: str, owner_employee_id: str) -> None:
        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            record = self._records.get(session_id)
            if record is None and self._repository is not None:
                snapshot = self._repository.get(session_id)
                if snapshot is None:
                    raise SessionNotFoundError("会话不存在或已过期")
                if now - snapshot.last_accessed_at > self.idle_ttl_seconds:
                    self._repository.delete(session_id)
                    raise SessionNotFoundError("会话不存在或已过期")
                if snapshot.owner_employee_id != owner_employee_id:
                    raise SessionAccessDeniedError("无权访问该会话")
                self._repository.delete(session_id)
                return
            if record is None:
                raise SessionNotFoundError("会话不存在或已过期")
            if record.owner_employee_id != owner_employee_id:
                raise SessionAccessDeniedError("无权访问该会话")
            if record.busy:
                raise SessionBusyError("会话正在处理消息，请稍后重试")
            self._records.pop(session_id, None)
            if self._repository is not None:
                self._repository.delete(session_id)

    def clear(self) -> None:
        """仅清理进程内缓存；持久化仓库中的会话保留供重启恢复。"""

        with self._lock:
            self._records.clear()
