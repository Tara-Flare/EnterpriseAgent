"""进程内多轮会话存储：随机 ID、所有者绑定、TTL、容量与串行锁。"""

from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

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
    """受限容量与空闲 TTL 的进程内会话管理器。"""

    def __init__(
        self,
        *,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        idle_ttl_seconds: float = DEFAULT_SESSION_IDLE_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        token_factory: Callable[[], str] | None = None,
    ) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions 必须大于 0")
        if idle_ttl_seconds <= 0:
            raise ValueError("idle_ttl_seconds 必须大于 0")
        self.max_sessions = max_sessions
        self.idle_ttl_seconds = float(idle_ttl_seconds)
        self._clock = clock
        self._token_factory = token_factory or (lambda: secrets.token_urlsafe(32))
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

    def purge_expired(self) -> int:
        with self._lock:
            return self._purge_expired_locked(self._clock())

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
            if len(self._records) >= self.max_sessions:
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
            for _ in range(5):
                session_id = self._token_factory()
                if session_id and session_id not in self._records:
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
            self._records[session_id] = record
            return record

    def get_owned(self, session_id: str, owner_employee_id: str) -> SessionRecord:
        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            record = self._records.get(session_id)
            if record is None:
                raise SessionNotFoundError("会话不存在或已过期")
            if record.owner_employee_id != owner_employee_id:
                raise SessionAccessDeniedError("无权访问该会话")
            record.last_accessed_at = now
            return record

    def acquire_owned(self, session_id: str, owner_employee_id: str) -> SessionRecord:
        """标记会话正在执行，防止并发删除/过期/容量回收复用同一会话。"""

        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            record = self._records.get(session_id)
            if record is None:
                raise SessionNotFoundError("会话不存在或已过期")
            if record.owner_employee_id != owner_employee_id:
                raise SessionAccessDeniedError("无权访问该会话")
            record.busy = True
            record.last_accessed_at = now
            return record

    def release_owned(self, session_id: str, owner_employee_id: str) -> None:
        now = self._clock()
        with self._lock:
            record = self._records.get(session_id)
            if record is None or record.owner_employee_id != owner_employee_id:
                return
            record.busy = False
            record.last_accessed_at = now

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

    def delete_owned(self, session_id: str, owner_employee_id: str) -> None:
        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            record = self._records.get(session_id)
            if record is None:
                raise SessionNotFoundError("会话不存在或已过期")
            if record.owner_employee_id != owner_employee_id:
                raise SessionAccessDeniedError("无权访问该会话")
            if record.busy:
                raise SessionBusyError("会话正在处理消息，请稍后重试")
            self._records.pop(session_id, None)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
