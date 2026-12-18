"""Streamlit 前端 HTTP 客户端：统一超时、错误映射且不自动重试 POST。"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import httpx

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_API_TIMEOUT = 120.0
HEALTH_TIMEOUT = 5.0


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

        if response.status_code >= 400:
            request_id = response.headers.get("X-Request-ID")
            if response.status_code == 401:
                raise ApiAuthenticationError(
                    "认证失败，请检查 Bearer 凭证",
                    status_code=401,
                    request_id=request_id,
                ) from None
            if response.status_code == 403:
                raise ApiAccessDeniedError(
                    "无权访问该会话",
                    status_code=403,
                    request_id=request_id,
                ) from None
            if response.status_code == 404:
                raise ApiNotFoundError(
                    "会话不存在或已过期",
                    status_code=404,
                    request_id=request_id,
                ) from None
            if response.status_code == 422:
                raise ApiValidationError(
                    "请求参数不正确",
                    status_code=422,
                    request_id=request_id,
                ) from None
            if response.status_code >= 500:
                raise ApiServiceError(
                    "服务暂时不可用，请稍后重试",
                    status_code=response.status_code,
                    request_id=request_id,
                ) from None
            raise ApiClientError(
                f"请求失败（HTTP {response.status_code}）",
                status_code=response.status_code,
                request_id=request_id,
            ) from None

        if response.status_code == 204:
            return None
        try:
            payload = response.json()
        except ValueError as error:
            raise ApiClientError("服务返回内容格式异常") from error
        if not isinstance(payload, dict):
            raise ApiClientError("服务返回内容格式异常")
        return payload

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health", timeout=min(HEALTH_TIMEOUT, self.timeout))

    def me(self, token: str) -> dict[str, Any]:
        return self._request("GET", "/api/v1/me", token=token)

    def modes(self, token: str) -> dict[str, Any]:
        return self._request("GET", "/api/v1/modes", token=token)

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

    def delete_session(self, session_id: str, token: str) -> None:
        safe_id = quote(session_id, safe="")
        self._request(
            "DELETE",
            f"/api/v1/sessions/{safe_id}",
            token=token,
        )

