"""FastAPI 请求级 RequestControl 创建、线程池执行与客户端断开协作式取消。"""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
from typing import Any

from fastapi import Request
from starlette.concurrency import run_in_threadpool

from enterpriseagent.events import (
    EventSink,
    emit_control_terminal,
    emit_error_terminal,
)
from enterpriseagent.request_control import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    RequestControl,
    RequestControlError,
)

logger = logging.getLogger(__name__)
DISCONNECT_POLL_SECONDS = 0.02


def _configured_timeout(request: Request) -> float:
    settings = getattr(request.app.state, "settings", None)
    raw = getattr(settings, "request_timeout_seconds", DEFAULT_REQUEST_TIMEOUT_SECONDS)
    if isinstance(raw, bool):
        return DEFAULT_REQUEST_TIMEOUT_SECONDS
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_REQUEST_TIMEOUT_SECONDS
    if not math.isfinite(timeout) or timeout <= 0:
        return DEFAULT_REQUEST_TIMEOUT_SECONDS
    return timeout


def build_request_control(request: Request) -> RequestControl:
    """为单次 HTTP 请求创建独立 RequestControl。"""

    return RequestControl(timeout_seconds=_configured_timeout(request))


def invoke_with_request_control(
    func: Any,
    *args: Any,
    request_control: RequestControl | None = None,
    event_sink: EventSink | None = None,
    **kwargs: Any,
) -> Any:
    """兼容既有测试 FakeService：仅目标方法声明上下文参数时传入。"""

    optional = {
        "request_control": request_control,
        "event_sink": event_sink,
    }
    if request_control is None and event_sink is None:
        return func(*args, **kwargs)
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        if request_control is not None:
            kwargs["request_control"] = request_control
        if event_sink is not None:
            kwargs["event_sink"] = event_sink
        return func(*args, **kwargs)
    accepts_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    for name, value in optional.items():
        if value is not None and (name in parameters or accepts_kwargs):
            kwargs[name] = value
    return func(*args, **kwargs)


async def run_in_threadpool_with_control(
    request: Request,
    control: RequestControl,
    func: Any,
    *args: Any,
    event_sink: EventSink | None = None,
    **kwargs: Any,
) -> Any:
    """在线程池执行同步业务，并轮询客户端断开后设置协作式取消信号。

    同步阻塞调用不会被强制终止；本函数不会取消外层任务后假装底层已停止，
    而是等待线程内业务完成其清理路径（MySQL 关闭、会话锁释放）后再返回。
    """

    def _call() -> Any:
        return invoke_with_request_control(
            func,
            *args,
            request_control=control,
            event_sink=event_sink,
            **kwargs,
        )

    worker = asyncio.create_task(run_in_threadpool(_call))
    try:
        while not worker.done():
            try:
                if await request.is_disconnected():
                    control.cancel()
            except Exception as error:  # noqa: BLE001 - 断开检测失败不应中断请求
                logger.debug(
                    "api_disconnect_probe_failed category=%s",
                    type(error).__name__,
                )
            await asyncio.sleep(DISCONNECT_POLL_SECONDS)
        return await worker
    except asyncio.CancelledError:
        control.cancel()
        try:
            # 协作式取消后等待在途线程退出，避免外层提前结束造成资源误判。
            await asyncio.shield(worker)
        except BaseException as error:  # noqa: BLE001 - 保留原始取消语义
            logger.debug(
                "api_request_cancel_wait_interrupted category=%s",
                type(error).__name__,
            )
        raise


_SAFE_ROUTE_ERROR_CATEGORIES: dict[str, str] = {
    "ApiAuthenticationError": "authentication_error",
    "InfrastructureError": "infrastructure_error",
}


def emit_route_error(
    event_sink: EventSink | None,
    error: Exception,
) -> None:
    """路由层兜底终止事件；服务层已发布时由 EventSink 去重。

    SSE 响应一旦建立，预检之后的异常不再修改 HTTP 状态码，而是统一转换为
    单一、脱敏的终止事件（error / cancelled / deadline_exceeded）。
    """

    if isinstance(error, RequestControlError):
        emit_control_terminal(event_sink, error)
    else:
        category = _SAFE_ROUTE_ERROR_CATEGORIES.get(
            type(error).__name__,
            "route_error",
        )
        emit_error_terminal(event_sink, category=category)
