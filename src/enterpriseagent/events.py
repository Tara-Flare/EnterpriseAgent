"""请求级实时执行事件模型与受控事件发布器。"""

from __future__ import annotations

import copy
import json
import logging
import math
import threading
import time
from collections.abc import Callable, Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from enterpriseagent.request_control import (
    RequestCancelledError,
    RequestControlError,
    RequestDeadlineExceededError,
)

logger = logging.getLogger(__name__)


class EventType(StrEnum):
    STARTED = "started"
    ROUTE_STARTED = "route_started"
    ROUTE_FINISHED = "route_finished"
    NODE_STARTED = "node_started"
    NODE_FINISHED = "node_finished"
    TOOL_STARTED = "tool_started"
    TOOL_FINISHED = "tool_finished"
    RETRIEVAL_STARTED = "retrieval_started"
    RETRIEVAL_FINISHED = "retrieval_finished"
    RERANK_STARTED = "rerank_started"
    RERANK_FINISHED = "rerank_finished"
    ANSWER_STARTED = "answer_started"
    VERIFICATION_STARTED = "verification_started"
    VERIFICATION_FINISHED = "verification_finished"
    FINAL = "final"
    ERROR = "error"
    CANCELLED = "cancelled"
    DEADLINE_EXCEEDED = "deadline_exceeded"


TERMINAL_EVENT_TYPES: frozenset[EventType] = frozenset(
    {
        EventType.FINAL,
        EventType.ERROR,
        EventType.CANCELLED,
        EventType.DEADLINE_EXCEEDED,
    }
)

_FINAL_PAYLOAD_FIELDS = frozenset(
    {
        "request_id",
        "session_id",
        "status",
        "answer",
        "citations",
        "initial_route",
        "final_path",
        "tool_trace",
        "verification_status",
        "token_usage",
        "token_usage_available",
        "latencies_ms",
        "tool_call_count",
        "retrieval_count",
        "agent_diagnostics",
        "execution_id",
        "thread_id",
        "execution_status",
        "agent_status",
        "error_summary",
        "confirmation_required",
        "confirmation_prompt",
    }
)

_ALLOWED_PAYLOAD_FIELDS: dict[EventType, frozenset[str]] = {
    EventType.STARTED: frozenset({"mode", "path"}),
    EventType.ROUTE_STARTED: frozenset({"mode"}),
    EventType.ROUTE_FINISHED: frozenset(
        {"route", "fallback", "calls", "latency_ms", "status", "error_category"}
    ),
    EventType.NODE_STARTED: frozenset({"node", "path"}),
    EventType.NODE_FINISHED: frozenset(
        {"node", "status", "elapsed_ms", "error_category"}
    ),
    EventType.TOOL_STARTED: frozenset({"tool_name"}),
    EventType.TOOL_FINISHED: frozenset(
        {"tool_name", "status", "elapsed_ms", "error_category"}
    ),
    EventType.RETRIEVAL_STARTED: frozenset({"mode", "top_k"}),
    EventType.RETRIEVAL_FINISHED: frozenset(
        {
            "status",
            "returned_count",
            "rerank_status",
            "elapsed_ms",
            "error_category",
        }
    ),
    EventType.RERANK_STARTED: frozenset({"candidate_count", "top_n"}),
    EventType.RERANK_FINISHED: frozenset(
        {
            "status",
            "attempts",
            "token_total",
            "elapsed_ms",
            "error_category",
        }
    ),
    EventType.ANSWER_STARTED: frozenset({"path"}),
    EventType.VERIFICATION_STARTED: frozenset({"path"}),
    EventType.VERIFICATION_FINISHED: frozenset(
        {
            "status",
            "verifier_calls",
            "contradiction_count",
            "unsupported_claim_count",
            "repair_attempted",
            "repair_success",
            "elapsed_ms",
            "error_category",
        }
    ),
    EventType.FINAL: _FINAL_PAYLOAD_FIELDS,
    EventType.ERROR: frozenset({"category"}),
    EventType.CANCELLED: frozenset({"reason"}),
    EventType.DEADLINE_EXCEEDED: frozenset({"reason"}),
}


class ExecutionEvent(BaseModel):
    """单条受控执行事件；payload 仅包含白名单字段。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str = Field(min_length=1)
    sequence: int = Field(ge=1)
    event_type: EventType
    timestamp: float
    elapsed_ms: float = Field(ge=0.0)
    payload: dict[str, Any] = Field(default_factory=dict)


def _is_json_like(value: Any) -> bool:
    if value is None or isinstance(value, (str, int, float, bool)):
        return not isinstance(value, float) or math.isfinite(value)
    if isinstance(value, list):
        return all(_is_json_like(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and _is_json_like(item)
            for key, item in value.items()
        )
    return False


def _sanitize_payload(
    event_type: EventType,
    payload: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {}
    allowed = _ALLOWED_PAYLOAD_FIELDS.get(event_type, frozenset())
    sanitized: dict[str, Any] = {}
    for key in allowed:
        if key not in payload:
            continue
        value = payload[key]
        if event_type is EventType.FINAL:
            if _is_json_like(value):
                sanitized[key] = copy.deepcopy(value)
            continue
        if isinstance(value, StrEnum):
            value = value.value
        if value is None or isinstance(value, (bool, int)):
            sanitized[key] = value
        elif isinstance(value, float):
            if math.isfinite(value):
                sanitized[key] = value
        elif isinstance(value, str):
            sanitized[key] = value[:200]
    return sanitized


class EventSink:
    """请求级事件收集器；线程安全、序号递增、最多一个终止事件。"""

    def __init__(
        self,
        request_id: str,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        on_event: Callable[[ExecutionEvent], None] | None = None,
    ) -> None:
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("request_id 不能为空")
        self._request_id = request_id
        self._clock = clock
        self._wall_clock = wall_clock
        self._started_at = clock()
        self._sequence = 0
        self._events: list[ExecutionEvent] = []
        self._started_emitted = False
        self._terminal_emitted = False
        self._lock = threading.Lock()
        self._subscribers: list[Callable[[ExecutionEvent], None]] = []
        if on_event is not None:
            self._subscribers.append(on_event)

    @property
    def request_id(self) -> str:
        return self._request_id

    @property
    def events(self) -> list[ExecutionEvent]:
        with self._lock:
            return list(self._events)

    @property
    def started_emitted(self) -> bool:
        with self._lock:
            return self._started_emitted

    @property
    def terminal_emitted(self) -> bool:
        with self._lock:
            return self._terminal_emitted

    def subscribe(
        self,
        callback: Callable[[ExecutionEvent], None],
    ) -> Callable[[], None]:
        """订阅未来事件；不重放历史事件，返回取消订阅函数。"""

        if not callable(callback):
            raise TypeError("callback 必须可调用")
        with self._lock:
            self._subscribers.append(callback)

        def unsubscribe() -> None:
            with self._lock:
                try:
                    self._subscribers.remove(callback)
                except ValueError:
                    return

        return unsubscribe

    def unsubscribe(self, callback: Callable[[ExecutionEvent], None]) -> None:
        with self._lock:
            try:
                self._subscribers.remove(callback)
            except ValueError:
                return

    def emit(
        self,
        event_type: EventType | str,
        payload: Mapping[str, Any] | None = None,
    ) -> ExecutionEvent | None:
        """发布事件；自身任何异常均被隔离，不影响业务执行。"""

        try:
            with self._lock:
                if self._terminal_emitted:
                    return None
                try:
                    resolved = EventType(event_type)
                except (TypeError, ValueError):
                    logger.warning("event_sink_invalid_type")
                    return None
                if resolved is EventType.STARTED and self._started_emitted:
                    return None
                sanitized = _sanitize_payload(resolved, payload)
                sequence = self._sequence + 1
                now = self._clock()
                timestamp = float(self._wall_clock())
                elapsed_ms = max(0.0, (now - self._started_at) * 1000)
                if not math.isfinite(timestamp) or not math.isfinite(elapsed_ms):
                    return None
                event = ExecutionEvent(
                    request_id=self._request_id,
                    sequence=sequence,
                    event_type=resolved,
                    timestamp=timestamp,
                    elapsed_ms=round(elapsed_ms, 3),
                    payload=sanitized,
                )
                self._sequence = sequence
                self._events.append(event)
                if resolved is EventType.STARTED:
                    self._started_emitted = True
                if resolved in TERMINAL_EVENT_TYPES:
                    self._terminal_emitted = True
                subscribers = tuple(self._subscribers)
            # 回调在锁外执行；单个订阅者异常不影响其他订阅者或业务。
            for callback in subscribers:
                try:
                    callback(event)
                except Exception as error:  # noqa: BLE001 - 订阅者异常隔离
                    logger.warning(
                        "event_sink_subscriber_failed category=%s",
                        type(error).__name__,
                    )
            return event
        except Exception as error:  # noqa: BLE001 - 事件发布不得破坏业务
            logger.warning(
                "event_sink_emit_failed category=%s",
                type(error).__name__,
            )
            return None


def emit_event(
    sink: EventSink | Any | None,
    event_type: EventType | str,
    payload: Mapping[str, Any] | None = None,
) -> ExecutionEvent | None:
    """安全发布事件；sink 为空或异常时保持业务无感。"""

    if sink is None:
        return None
    emit = getattr(sink, "emit", None)
    if not callable(emit):
        return None
    try:
        return emit(event_type, payload)
    except Exception as error:  # noqa: BLE001 - 外部/测试 sink 异常也不影响业务
        logger.warning(
            "event_sink_emit_failed category=%s",
            type(error).__name__,
        )
        return None


def emit_started(
    sink: EventSink | Any | None,
    *,
    mode: str | None = None,
    path: str | None = None,
) -> ExecutionEvent | None:
    payload: dict[str, Any] = {}
    if mode is not None:
        payload["mode"] = mode
    if path is not None:
        payload["path"] = path
    return emit_event(sink, EventType.STARTED, payload)


def emit_control_terminal(
    sink: EventSink | Any | None,
    error: RequestControlError,
) -> ExecutionEvent | None:
    if isinstance(error, RequestCancelledError):
        return emit_event(
            sink,
            EventType.CANCELLED,
            {"reason": error.code},
        )
    if isinstance(error, RequestDeadlineExceededError):
        return emit_event(
            sink,
            EventType.DEADLINE_EXCEEDED,
            {"reason": error.code},
        )
    return emit_event(
        sink,
        EventType.ERROR,
        {"category": "request_control_error"},
    )


def emit_error_terminal(
    sink: EventSink | Any | None,
    *,
    category: str = "execution_error",
) -> ExecutionEvent | None:
    safe_category = "".join(
        char for char in str(category) if char.isalnum() or char == "_"
    )[:80] or "execution_error"
    return emit_event(sink, EventType.ERROR, {"category": safe_category})


def event_types(sink: EventSink | None) -> list[str]:
    if sink is None:
        return []
    return [event.event_type.value for event in sink.events]


def final_payload_from_response(response: Any) -> dict[str, Any]:
    """从脱敏 API 响应模型生成 final payload；拒绝非白名单顶层字段。"""

    if hasattr(response, "model_dump"):
        data = response.model_dump(mode="json")
    elif isinstance(response, Mapping):
        data = dict(response)
    else:
        return {}
    return {
        key: value
        for key, value in data.items()
        if key in _FINAL_PAYLOAD_FIELDS and _is_json_like(value)
    }


def sanitize_payload_for_test(event_type: EventType | str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """供测试验证白名单过滤；生产代码通过 EventSink.emit 使用同一逻辑。"""

    return _sanitize_payload(EventType(event_type), payload)


# 供测试/调用方确认 JSON 序列化兼容性。
def event_to_json(event: ExecutionEvent) -> str:
    return json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
