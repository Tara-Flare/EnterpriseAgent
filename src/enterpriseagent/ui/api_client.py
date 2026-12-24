"""Streamlit 前端 HTTP 客户端：统一超时、错误映射且不自动重试 POST。"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Iterator
from typing import Any
from urllib.parse import quote

import httpx

DEFAULT_API_BASE_URL = "http://127.0.0.1:18010"
DEFAULT_API_TIMEOUT = 120.0
HEALTH_TIMEOUT = 5.0
READINESS_TIMEOUT = 10.0


class ApiClientError(Exception):
    """API 客户端安全错误基类。"""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.request_id = request_id

    def user_message(self) -> str:
        return self.message


class ApiAuthenticationError(ApiClientError):
    """401 认证失败或凭证缺失。"""


class ApiAccessDeniedError(ApiClientError):
    """403 会话所有者校验失败。"""


class ApiNotFoundError(ApiClientError):
    """404 会话不存在/过期或资源不存在。"""


class ApiValidationError(ApiClientError):
    """422 请求参数校验失败。"""


class ApiServiceError(ApiClientError):
    """503/500 服务端基础设施异常。"""


class ApiTimeoutError(ApiClientError):
    """请求超时；不自动重发 POST。"""


class ApiCitationStaleError(ApiClientError):
    """引用来源版本变化或已失效（409）。"""


class ApiConnectionError(ApiClientError):
    """无法连接 API 服务。"""


def default_api_base_url() -> str:
    return os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL).strip().rstrip("/")


def default_api_timeout() -> float:
    raw = os.getenv("API_TIMEOUT", str(DEFAULT_API_TIMEOUT))
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_API_TIMEOUT
    return timeout if timeout > 0 else DEFAULT_API_TIMEOUT


def parse_sse_stream(
    lines: Iterable[str],
    *,
    on_heartbeat: Callable[[str], None] | None = None,
) -> Iterator[dict[str, Any]]:
    """解析 SSE 行流，支持 id/event/data、多行 data、心跳注释与空行分帧。"""

    frame_id: str | None = None
    event_name: str | None = None
    data_lines: list[str] = []

    def dispatch() -> dict[str, Any] | None:
        nonlocal frame_id, event_name, data_lines
        if frame_id is None and event_name is None and not data_lines:
            return None
        raw_data = "\n".join(data_lines)
        parsed_data: Any = None
        if data_lines:
            try:
                parsed_data = json.loads(raw_data)
            except ValueError as error:
                frame_id = None
                event_name = None
                data_lines = []
                raise ApiClientError("流式响应数据格式异常") from error
        event = {
            "id": frame_id,
            "event": event_name or "message",
            "data": parsed_data,
        }
        frame_id = None
        event_name = None
        data_lines = []
        return event

    for raw_line in lines:
        line = raw_line.removesuffix("\n").removesuffix("\r")
        if line == "":
            event = dispatch()
            if event is not None:
                yield event
            continue
        if line.startswith(":"):
            if on_heartbeat is not None:
                on_heartbeat(line[1:].strip())
            continue
        field, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if field == "id":
            frame_id = value
        elif field == "event":
            event_name = value
        elif field == "data":
            data_lines.append(value)
    event = dispatch()
    if event is not None:
        yield event


class ApiClient:
    """通过 HTTP 调用 FastAPI 服务，不在前端访问数据库/Qdrant/LLM。"""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = (base_url or default_api_base_url()).strip().rstrip("/")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("API_BASE_URL 必须是 http 或 https 地址")
        self.timeout = timeout if timeout and timeout > 0 else default_api_timeout()
        self._transport = transport

    def _headers(self, token: str | None) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if token is not None:
            cleaned = token.strip()
            if not cleaned:
                raise ApiAuthenticationError("未提供 Bearer 凭证")
            headers["Authorization"] = f"Bearer {cleaned}"
        return headers

    def _request(
        self,
        method: str,
        path: str,
        *,
        token: str | None = None,
        json_body: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        headers = self._headers(token)
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=timeout or self.timeout,
                transport=self._transport,
            ) as client:
                response = client.request(
                    method,
                    path,
                    headers=headers,
                    json=json_body,
                )
        except httpx.TimeoutException as error:
            raise ApiTimeoutError("请求超时，请稍后手动重试") from error
        except httpx.HTTPError as error:
            raise ApiConnectionError("无法连接 API 服务，请检查服务是否启动") from error

        self._raise_for_status(response)

        if response.status_code == 204:
            return None
        try:
            payload = response.json()
        except ValueError as error:
            raise ApiClientError("服务返回内容格式异常") from error
        if not isinstance(payload, dict):
            raise ApiClientError("服务返回内容格式异常")
        return payload

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        request_id = response.headers.get("X-Request-ID")
        if response.status_code == 401:
            raise ApiAuthenticationError(
                "认证失败，请检查 Bearer 凭证",
                status_code=401,
                request_id=request_id,
            )
        if response.status_code == 403:
            raise ApiAccessDeniedError(
                "无权访问该会话",
                status_code=403,
                request_id=request_id,
            )
        if response.status_code == 404:
            raise ApiNotFoundError(
                "会话不存在或已过期",
                status_code=404,
                request_id=request_id,
            )
        if response.status_code == 422:
            raise ApiValidationError(
                "请求参数不正确",
                status_code=422,
                request_id=request_id,
            )
        if response.status_code >= 500:
            raise ApiServiceError(
                "服务暂时不可用，请稍后重试",
                status_code=response.status_code,
                request_id=request_id,
            )
        raise ApiClientError(
            f"请求失败（HTTP {response.status_code}）",
            status_code=response.status_code,
            request_id=request_id,
        )

    def _stream_post(
        self,
        path: str,
        *,
        token: str,
        json_body: dict[str, Any],
        on_heartbeat: Callable[[str], None] | None = None,
    ) -> Iterator[dict[str, Any]]:
        headers = self._headers(token)
        try:
            with (
                httpx.Client(
                    base_url=self.base_url,
                    timeout=self.timeout,
                    transport=self._transport,
                ) as client,
                client.stream(
                    "POST",
                    path,
                    headers=headers,
                    json=json_body,
                ) as response,
            ):
                self._raise_for_status(response)
                yield from parse_sse_stream(
                    response.iter_lines(),
                    on_heartbeat=on_heartbeat,
                )
        except httpx.TimeoutException as error:
            raise ApiTimeoutError("请求超时，请稍后手动重试") from error
        except httpx.HTTPError as error:
            raise ApiConnectionError("无法连接 API 服务，请检查服务是否启动") from error

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health", timeout=min(HEALTH_TIMEOUT, self.timeout))

    def readiness(self, token: str) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/readiness",
            token=token,
            timeout=min(READINESS_TIMEOUT, self.timeout),
        )

    def me(self, token: str) -> dict[str, Any]:
        return self._request("GET", "/api/v1/me", token=token)

    def modes(self, token: str) -> dict[str, Any]:
        return self._request("GET", "/api/v1/modes", token=token)

    def citation_preview(self, citation_id: str, token: str) -> dict[str, Any]:
        """获取受保护引用预览；GET 不重试，错误映射为明确提示。"""

        safe_id = quote(str(citation_id or ""), safe="")
        try:
            return self._request(
                "GET",
                f"/api/v1/citations/{safe_id}/preview",
                token=token,
            )
        except ApiNotFoundError as error:
            raise ApiNotFoundError(
                "引用预览已过期或不存在，请重新提问获取最新引用",
                status_code=error.status_code,
                request_id=error.request_id,
            ) from error
        except ApiAccessDeniedError as error:
            raise ApiAccessDeniedError(
                "无权查看该引用来源，或当前身份不再具备访问权限",
                status_code=error.status_code,
                request_id=error.request_id,
            ) from error
        except ApiClientError as error:
            if error.status_code == 409:
                raise ApiCitationStaleError(
                    "引用来源版本变化或已失效，请重新提问获取最新引用",
                    status_code=409,
                    request_id=error.request_id,
                ) from error
            raise

    def chat(self, question: str, mode: str, token: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/chat",
            token=token,
            json_body={"question": question, "mode": mode},
        )

    def create_session(self, mode: str, token: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/sessions",
            token=token,
            json_body={"mode": mode},
        )

    def send_message(
        self,
        session_id: str,
        question: str,
        token: str,
    ) -> dict[str, Any]:
        safe_id = quote(session_id, safe="")
        return self._request(
            "POST",
            f"/api/v1/sessions/{safe_id}/messages",
            token=token,
            json_body={"question": question},
        )

    def stream_chat(
        self,
        question: str,
        mode: str,
        token: str,
        *,
        on_heartbeat: Callable[[str], None] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """单轮流式请求；不自动重试 POST。"""

        return self._stream_post(
            "/api/v1/chat/stream",
            token=token,
            json_body={"question": question, "mode": mode},
            on_heartbeat=on_heartbeat,
        )

    def stream_message(
        self,
        session_id: str,
        question: str,
        token: str,
        *,
        on_heartbeat: Callable[[str], None] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """多轮会话流式请求；不自动重试 POST。"""

        safe_id = quote(session_id, safe="")
        return self._stream_post(
            f"/api/v1/sessions/{safe_id}/messages/stream",
            token=token,
            json_body={"question": question},
            on_heartbeat=on_heartbeat,
        )

    def delete_session(self, session_id: str, token: str) -> None:
        safe_id = quote(session_id, safe="")
        self._request(
            "DELETE",
            f"/api/v1/sessions/{safe_id}",
            token=token,
        )
