"""Streamlit API 客户端测试：HTTP 路径、认证、错误映射与不自动重试。"""

from __future__ import annotations

import httpx
import pytest

from enterpriseagent.ui.api_client import (
    ApiAccessDeniedError,
    ApiAuthenticationError,
    ApiCitationStaleError,
    ApiClient,
    ApiConnectionError,
    ApiNotFoundError,
    ApiServiceError,
    ApiTimeoutError,
    ApiValidationError,
    default_api_base_url,
    default_api_timeout,
)


def test_env_defaults(monkeypatch) -> None:
    monkeypatch.delenv("API_BASE_URL", raising=False)
    monkeypatch.delenv("API_TIMEOUT", raising=False)
    assert default_api_base_url() == "http://127.0.0.1:18010"
    assert default_api_timeout() == 120.0
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9000/")
    monkeypatch.setenv("API_TIMEOUT", "45")
    assert default_api_base_url() == "http://127.0.0.1:9000"
    assert default_api_timeout() == 45.0


def test_client_endpoints_and_bearer_header() -> None:
    seen: list[tuple[str, str, dict[str, str], dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = None
        if request.content:
            import json

            payload = json.loads(request.content.decode("utf-8"))
        seen.append(
            (
                request.method,
                request.url.path,
                dict(request.headers),
                payload,
            )
        )
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/api/v1/readiness":
            return httpx.Response(
                200,
                json={
                    "api": "ready",
                    "mysql": "ready",
                    "qdrant": "ready",
                    "llm_configuration": "ready",
                    "overall": "ready",
                },
            )
        if request.url.path == "/api/v1/me":
            return httpx.Response(200, json={"employee_id": "E0002"})
        if request.url.path == "/api/v1/modes":
            return httpx.Response(200, json={"default": "efficient", "modes": []})
        if request.url.path == "/api/v1/chat":
            return httpx.Response(200, json={"status": "success", "answer": "ok"})
        if request.url.path == "/api/v1/sessions" and request.method == "POST":
            return httpx.Response(201, json={"session_id": "s-1", "mode": "efficient"})
        if request.url.path == "/api/v1/sessions/s-1/messages":
            return httpx.Response(200, json={"status": "success", "session_id": "s-1"})
        if request.url.path == "/api/v1/sessions/s-1" and request.method == "DELETE":
            return httpx.Response(204)
        if request.url.path == "/api/v1/citations/cit_abc1/preview":
            return httpx.Response(
                200,
                json={
                    "citation_id": "cit_abc1",
                    "label": "C1",
                    "document_id": "FIN-001",
                    "title": "差旅制度",
                    "version": "2.0",
                    "source_format": "markdown",
                    "preview_type": "markdown_section",
                    "location": "章节：住宿标准 / 行 1-2",
                },
            )
        return httpx.Response(404, json={"detail": "not found"})

    client = ApiClient(
        "http://api.test/",
        timeout=30,
        transport=httpx.MockTransport(handler),
    )
    assert client.health()["status"] == "ok"
    assert client.readiness("token-e0002")["overall"] == "ready"
    assert client.me("token-e0002")["employee_id"] == "E0002"
    assert client.modes("token-e0002")["default"] == "efficient"
    assert client.chat("问题", "efficient", "token-e0002")["status"] == "success"
    assert client.create_session("efficient", "token-e0002")["session_id"] == "s-1"
    assert (
        client.send_message("s-1", "追问", "token-e0002")["session_id"] == "s-1"
    )
    assert client.delete_session("s-1", "token-e0002") is None
    preview = client.citation_preview("cit_abc1", "token-e0002")
    assert preview["preview_type"] == "markdown_section"

    assert [item[0:2] for item in seen] == [
        ("GET", "/health"),
        ("GET", "/api/v1/readiness"),
        ("GET", "/api/v1/me"),
        ("GET", "/api/v1/modes"),
        ("POST", "/api/v1/chat"),
        ("POST", "/api/v1/sessions"),
        ("POST", "/api/v1/sessions/s-1/messages"),
        ("DELETE", "/api/v1/sessions/s-1"),
        ("GET", "/api/v1/citations/cit_abc1/preview"),
    ]
    assert seen[-1][2]["authorization"] == "Bearer token-e0002"
    assert "authorization" not in seen[0][2]
    for method, path, headers, payload in seen[1:7]:
        assert headers["authorization"] == "Bearer token-e0002"
    assert seen[4][3] == {"question": "问题", "mode": "efficient"}
    assert seen[5][3] == {"mode": "efficient"}
    assert seen[6][3] == {"question": "追问"}


def test_missing_token_rejected_without_network() -> None:
    called = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called += 1
        return httpx.Response(200, json={})

    client = ApiClient("http://api.test", transport=httpx.MockTransport(handler))
    with pytest.raises(ApiAuthenticationError):
        client.me("")
    with pytest.raises(ApiAuthenticationError):
        client.chat("q", "efficient", "   ")
    assert called == 0


@pytest.mark.parametrize(
    ("status_code", "error_type"),
    [
        (401, ApiAuthenticationError),
        (403, ApiAccessDeniedError),
        (404, ApiNotFoundError),
        (422, ApiValidationError),
        (500, ApiServiceError),
        (503, ApiServiceError),
    ],
)
def test_http_error_mapping_hides_response_body(status_code, error_type) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={"detail": "SECRET_INTERNAL_STACK"},
            headers={"X-Request-ID": "req-1"},
        )

    client = ApiClient("http://api.test", transport=httpx.MockTransport(handler))
    with pytest.raises(error_type) as exc:
        client.chat("问题", "efficient", "tok")
    assert "SECRET_INTERNAL_STACK" not in str(exc.value)
    assert exc.value.status_code == status_code
    assert exc.value.request_id == "req-1"


def test_citation_preview_maps_expired_denied_and_stale_messages() -> None:
    cases = [
        (404, ApiNotFoundError, "引用预览已过期或不存在"),
        (403, ApiAccessDeniedError, "无权查看该引用来源"),
        (409, ApiCitationStaleError, "引用来源版本变化或已失效"),
    ]
    for status_code, error_type, expected in cases:
        def handler(
            request: httpx.Request,
            code: int = status_code,
        ) -> httpx.Response:
            return httpx.Response(
                code,
                json={"detail": "SECRET_DETAIL"},
                headers={"X-Request-ID": "req-c"},
            )

        client = ApiClient(
            "http://api.test",
            transport=httpx.MockTransport(handler),
        )
        with pytest.raises(error_type) as exc:
            client.citation_preview("cit_1", "tok")
        assert expected in str(exc.value)
        assert "SECRET_DETAIL" not in str(exc.value)
        assert exc.value.status_code == status_code
        assert exc.value.request_id == "req-c"


def test_timeout_does_not_retry_post_and_connection_error_is_safe() -> None:
    calls = 0

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timeout secret", request=request)

    client = ApiClient(
        "http://api.test",
        timeout=1,
        transport=httpx.MockTransport(timeout_handler),
    )
    with pytest.raises(ApiTimeoutError):
        client.send_message("session-1", "问题", "tok")
    assert calls == 1

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connect secret", request=request)

    client2 = ApiClient(
        "http://api.test",
        transport=httpx.MockTransport(connect_handler),
    )
    with pytest.raises(ApiConnectionError):
        client2.chat("问题", "efficient", "tok")


def test_invalid_base_url_rejected() -> None:
    with pytest.raises(ValueError):
        ApiClient("ftp://invalid")
