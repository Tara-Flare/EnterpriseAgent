"""FastAPI SSE 事件桥接、有界队列与流式响应生命周期管理。"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

import anyio
from fastapi import Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from enterpriseagent.api.request_execution import (
    emit_route_error,
    invoke_with_request_control,
)
from enterpriseagent.events import (
    TERMINAL_EVENT_TYPES,
    EventSink,
    EventType,
    ExecutionEvent,
    emit_error_terminal,
    emit_event,
    final_payload_from_response,
)
from enterpriseagent.request_control import RequestControl

logger = logging.getLogger(__name__)

SSE_HEARTBEAT_SECONDS = 15.0
SSE_QUEUE_MAX_SIZE = 64
SSE_HEARTBEAT_FRAME = ": heartbeat\n\n"
SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}


def format_sse_event(event: ExecutionEvent) -> str:
    """序列化单个 SSE 事件帧；data 为 ExecutionEvent JSON。"""

    data = event.model_dump_json()
    return (
        f"id: {event.sequence}\n"
        f"event: {event.event_type.value}\n"
        f"data: {data}\n\n"
    )


class EventStreamBridge:
    """同步 Agent 线程到异步 SSE 生成器的有界事件桥。"""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        max_queue_size: int = SSE_QUEUE_MAX_SIZE,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size 必须大于 0")
        self._loop = loop
        self._queue: asyncio.Queue[ExecutionEvent] = asyncio.Queue(
            maxsize=max_queue_size
        )
        self._closed = False
        self._terminal_enqueued = False
        self._dropped_progress_count = 0

    @property
    def dropped_progress_count(self) -> int:
        return self._dropped_progress_count

    @property
    def closed(self) -> bool:
        return self._closed

    def publish(self, event: ExecutionEvent) -> None:
        """从任意线程非阻塞投递事件到事件循环。"""

        try:
            self._loop.call_soon_threadsafe(self._enqueue, event)
        except RuntimeError:
            # 事件循环已关闭（例如客户端断开后的延迟事件），直接丢弃。
            return

    def _enqueue(self, event: ExecutionEvent) -> None:
        if self._closed or self._terminal_enqueued:
            return
        is_terminal = event.event_type in TERMINAL_EVENT_TYPES
        while self._queue.full():
            try:
                dropped = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if dropped.event_type not in TERMINAL_EVENT_TYPES:
                self._dropped_progress_count += 1
        try:
            self._queue.put_nowait(event)
            if is_terminal:
                self._terminal_enqueued = True
        except asyncio.QueueFull:
            # 理论上仅在并发极端情况下出现；终止事件必须优先保留。
            if is_terminal:
                while self._queue.full():
                    try:
                        dropped = self._queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if dropped.event_type not in TERMINAL_EVENT_TYPES:
                        self._dropped_progress_count += 1
                try:
                    self._queue.put_nowait(event)
                    self._terminal_enqueued = True
                except asyncio.QueueFull:
                    logger.warning("sse_terminal_event_dropped")
            else:
                self._dropped_progress_count += 1

    async def get(self, timeout: float | None = None) -> ExecutionEvent | None:
        if timeout is None:
            return await self._queue.get()
        try:
            return await asyncio.wait_for(self._queue.get(), timeout=timeout)
        except TimeoutError:
            return None

    def empty(self) -> bool:
        return self._queue.empty()

    def close(self) -> None:
        self._closed = True


class _StreamCleanup:
    """幂等清理：取消控制、关闭桥接并等待后台线程任务退出。"""

    def __init__(
        self,
        *,
        control: RequestControl,
        event_sink: EventSink,
        bridge: EventStreamBridge,
        worker_task: asyncio.Task[Any],
        unsubscribe: Callable[[], None],
    ) -> None:
        self._control = control
        self._event_sink = event_sink
        self._bridge = bridge
        self._worker_task = worker_task
        self._unsubscribe = unsubscribe
        self._task: asyncio.Task[None] | None = None

    async def _run(self) -> None:
        try:
            self._unsubscribe()
        except Exception:  # noqa: BLE001 - 清理不能中断
            logger.debug("sse_unsubscribe_failed")
        self._bridge.close()
        if not self._worker_task.done():
            self._control.cancel()
        try:
            await self._worker_task
        except BaseException as error:  # noqa: BLE001 - worker 异常已在任务中记录
            logger.debug(
                "sse_worker_finished_with_error category=%s",
                type(error).__name__,
            )

    async def wait(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())
        try:
            with anyio.CancelScope(shield=True):
                await self._task
        except BaseException as error:  # noqa: BLE001 - 清理等待不得掩盖原异常
            logger.debug(
                "sse_cleanup_wait_interrupted category=%s",
                type(error).__name__,
            )


class SSEStreamingResponse(StreamingResponse):
    """在 StreamingResponse 基础上保证生成器关闭与后台任务清理。"""

    def __init__(
        self,
        content: Any,
        *,
        cleanup: Callable[[], Awaitable[None]],
        **kwargs: Any,
    ) -> None:
        super().__init__(
            content,
            media_type="text/event-stream",
            headers=dict(SSE_HEADERS),
            **kwargs,
        )
        self._cleanup = cleanup

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except BaseException as error:  # noqa: BLE001 - 关闭生成器失败继续清理
                    logger.debug(
                        "sse_generator_close_failed category=%s",
                        type(error).__name__,
                    )
            try:
                await self._cleanup()
            except BaseException as error:  # noqa: BLE001 - 清理异常不向客户端泄露
                logger.debug(
                    "sse_response_cleanup_failed category=%s",
                    type(error).__name__,
                )


def sse_options(request: Request) -> tuple[float, int]:
    settings = getattr(request.app.state, "settings", None)
    raw_heartbeat = getattr(
        settings,
        "sse_heartbeat_seconds",
        SSE_HEARTBEAT_SECONDS,
    )
    raw_queue = getattr(settings, "sse_queue_max_size", SSE_QUEUE_MAX_SIZE)
    heartbeat = SSE_HEARTBEAT_SECONDS
    if not isinstance(raw_heartbeat, bool):
        try:
            parsed = float(raw_heartbeat)
        except (TypeError, ValueError):
            parsed = SSE_HEARTBEAT_SECONDS
        if math.isfinite(parsed) and parsed > 0:
            heartbeat = parsed
    max_queue_size = SSE_QUEUE_MAX_SIZE
    if not isinstance(raw_queue, bool):
        try:
            parsed_queue = int(raw_queue)
        except (TypeError, ValueError):
            parsed_queue = SSE_QUEUE_MAX_SIZE
        if parsed_queue >= 1:
            max_queue_size = parsed_queue
    return heartbeat, max_queue_size


async def preflight_stream(
    service: Any,
    *,
    employee_id: str,
    session_id: str | None = None,
) -> Any:
    """流开始前校验可信身份和会话访问权限，保持原 HTTP 错误语义。"""

    identity_loader = getattr(service, "get_identity", None)
    if callable(identity_loader):
        await run_in_threadpool(identity_loader, employee_id)
    if session_id is not None:
        validator = getattr(service, "validate_session_access", None)
        if callable(validator):
            return await run_in_threadpool(validator, session_id, employee_id)
    return None


def start_sse_stream(
    *,
    request_control: RequestControl,
    event_sink: EventSink,
    func: Callable[..., Any],
    args: tuple[Any, ...] = (),
    kwargs: Mapping[str, Any] | None = None,
    finalize: Callable[[Any], None] | None = None,
    started_payload: Mapping[str, Any] | None = None,
    heartbeat_seconds: float = SSE_HEARTBEAT_SECONDS,
    max_queue_size: int = SSE_QUEUE_MAX_SIZE,
) -> SSEStreamingResponse:
    """启动后台同步业务线程并通过 SSE 实时推送事件。

    响应建立前（preflight/路由校验）的错误保持普通 HTTP 状态码；响应建立后
    的异常以 HTTP 200 text/event-stream 返回单一脱敏终止事件
    （error / cancelled / deadline_exceeded），不再更改 HTTP 状态码。
    """

    loop = asyncio.get_running_loop()
    bridge = EventStreamBridge(loop, max_queue_size=max_queue_size)
    unsubscribe = event_sink.subscribe(bridge.publish)
    if started_payload is not None:
        emit_event(event_sink, EventType.STARTED, started_payload)
    call_kwargs = dict(kwargs or {})

    def _call() -> Any:
        return invoke_with_request_control(
            func,
            *args,
            request_control=request_control,
            event_sink=event_sink,
            **call_kwargs,
        )

    async def _worker() -> Any:
        try:
            result = await run_in_threadpool(_call)
        except Exception as error:
            emit_route_error(event_sink, error)
            raise
        try:
            if finalize is not None:
                finalize(result)
        except Exception as error:
            emit_route_error(event_sink, error)
            raise
        if not event_sink.terminal_emitted:
            emit_error_terminal(event_sink, category="stream_missing_terminal")
        return result

    worker_task = asyncio.create_task(_worker())
    cleanup = _StreamCleanup(
        control=request_control,
        event_sink=event_sink,
        bridge=bridge,
        worker_task=worker_task,
        unsubscribe=unsubscribe,
    )

    async def event_generator():
        terminal_seen = False
        try:
            while True:
                event = await bridge.get(timeout=heartbeat_seconds)
                if event is None:
                    if worker_task.done() and bridge.empty():
                        if not event_sink.terminal_emitted:
                            emit_error_terminal(
                                event_sink,
                                category="stream_worker_finished",
                            )
                            continue
                        await asyncio.sleep(0)
                        if bridge.empty():
                            break
                    yield SSE_HEARTBEAT_FRAME
                    continue
                yield format_sse_event(event)
                if event.event_type in TERMINAL_EVENT_TYPES:
                    terminal_seen = True
                    break
        except asyncio.CancelledError:
            request_control.cancel()
            raise
        finally:
            if not terminal_seen:
                request_control.cancel()
            await cleanup.wait()

    return SSEStreamingResponse(event_generator(), cleanup=cleanup.wait)


def emit_final_if_needed(
    event_sink: EventSink,
    response: Any,
) -> None:
    if event_sink.terminal_emitted:
        return
    emit_event(
        event_sink,
        EventType.FINAL,
        final_payload_from_response(response),
    )
