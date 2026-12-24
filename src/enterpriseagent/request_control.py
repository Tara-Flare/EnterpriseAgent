"""请求级总超时与协作式取消控制。

同步阻塞调用无法被 Python 强制中断；本模块只提供协作式检查点，
调用方应在外部调用前后及重试/工具切换前调用 ``check()``。
"""

from __future__ import annotations

import inspect
import math
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

DEFAULT_REQUEST_TIMEOUT_SECONDS = 90.0

T = TypeVar("T")


class RequestControlError(Exception):
    """请求控制异常基类；不得被普通业务 fallback 吞掉。"""

    code = "request_control_error"


class RequestCancelledError(RequestControlError):
    """客户端取消或显式取消请求。"""

    code = "cancelled"


class RequestDeadlineExceededError(RequestControlError):
    """请求总 deadline 已耗尽。"""

    code = "deadline_exceeded"


class RequestControl:
    """基于单调时钟的请求 deadline 与线程安全取消信号。"""

    def __init__(
        self,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(timeout_seconds, bool):
            raise TypeError("timeout_seconds 必须是数值")
        try:
            timeout = float(timeout_seconds)
        except (TypeError, ValueError) as error:
            raise TypeError("timeout_seconds 必须是数值") from error
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout_seconds 必须大于 0")
        self._clock = clock
        self._timeout_seconds = timeout
        self._deadline = clock() + timeout
        self._cancel_event = threading.Event()

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    @property
    def deadline(self) -> float:
        return self._deadline

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def remaining_seconds(self) -> float:
        """返回剩余预算秒数，永不为负。"""

        return max(0.0, self._deadline - self._clock())

    def elapsed_seconds(self) -> float:
        """返回自创建以来消耗的秒数，用于安全诊断。"""

        return max(0.0, self._timeout_seconds - self.remaining_seconds())

    def cancel(self) -> None:
        """线程安全地发出取消信号；幂等。"""

        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def check(self) -> None:
        """检查取消与 deadline；优先报告显式取消。"""

        if self._cancel_event.is_set():
            raise RequestCancelledError("请求已取消")
        if self.remaining_seconds() <= 0:
            raise RequestDeadlineExceededError("请求总超时已耗尽")

    def timeout_for(self, component_timeout: float) -> float:
        """返回组件超时与请求剩余时间的较小值，并先检查控制状态。"""

        self.check()
        if isinstance(component_timeout, bool):
            raise TypeError("component_timeout 必须是数值")
        try:
            timeout = float(component_timeout)
        except (TypeError, ValueError) as error:
            raise TypeError("component_timeout 必须是数值") from error
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("component_timeout 必须大于 0")
        remaining = self.remaining_seconds()
        if remaining <= 0:
            raise RequestDeadlineExceededError("请求总超时已耗尽")
        return max(0.001, min(timeout, remaining))

    def wait(self, seconds: float) -> None:
        """可取消等待，用于重试退避；不会睡过请求 deadline。"""

        self.check()
        if seconds <= 0:
            return
        remaining = self.remaining_seconds()
        if remaining <= 0:
            raise RequestDeadlineExceededError("请求总超时已耗尽")
        self._cancel_event.wait(min(float(seconds), remaining))
        self.check()


def check_request_control(control: RequestControl | None) -> None:
    """无控制对象时保持 CLI/非 API 调用兼容。"""

    if control is not None:
        control.check()


def call_with_request_control(
    func: Callable[..., T],
    *args: Any,
    request_control: RequestControl | None = None,
    event_sink: Any | None = None,
    **kwargs: Any,
) -> T:
    """仅在目标函数支持时传入请求控制/事件上下文，兼容既有 Fake/CLI 接口。"""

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


def wait_with_request_control(
    control: RequestControl | None,
    seconds: float,
) -> None:
    """重试退避：有控制对象时可取消且不睡过 deadline。"""

    if control is not None:
        control.wait(seconds)
        return
    time.sleep(seconds)
