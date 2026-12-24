"""P6.4 Streamlit SSE 交互与 ApiClient 流式解析测试（Mock/Fake，不调用真实模型）。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from enterpriseagent.ui import app as ui_app
from enterpriseagent.ui.api_client import (
    ApiAccessDeniedError,
    ApiAuthenticationError,
    ApiClient,
    ApiClientError,
    ApiServiceError,
    ApiTimeoutError,
    ApiValidationError,
    parse_sse_stream,
)
from enterpriseagent.ui.streaming import StreamProgressTracker

DEFAULT_MODES = {
    "default": "efficient",
    "modes": [
        {
            "name": "efficient",
            "label": "高效模式",
            "description": "自适应路由",
            "adaptive": True,
            "knowledge_mode": "naive",
            "enable_evidence_termination": False,
            "enable_evidence_verifier": False,
            "enable_planning_optimization": False,
            "enable_context_resolution": False,
        },
        {
            "name": "verified",
            "label": "增强验证模式",
            "description": "增强验证",
            "adaptive": True,
            "knowledge_mode": "naive",
            "enable_evidence_termination": True,
            "enable_evidence_verifier": True,
            "enable_planning_optimization": True,
            "enable_context_resolution": True,
        },
    ],
}

USERS = {
    "token-e0002": {
        "employee_id": "E0002",
        "role": "employee",
        "department": "hr",
    },
    "token-e0018": {
        "employee_id": "E0018",
        "role": "employee",
        "department": "finance",
    },
}


def make_response(
    *,
    status: str = "success",
    answer: str = "这是助手答案",
    verification_status: str | None = "passed",
    citations: list[dict[str, Any]] | None = None,
    tool_trace: list[dict[str, Any]] | None = None,
    session_id: str | None = "s-1",
) -> dict[str, Any]:
    return {
        "request_id": "req-ui",
        "session_id": session_id,
        "status": status,
        "answer": answer,
        "citations": citations or [],
        "initial_route": "agentic",
        "final_path": "agentic",
        "tool_trace": tool_trace or [],
        "verification_status": verification_status,
        "token_usage": {"llm_total": 10},
        "token_usage_available": {"llm_total": True},
        "latencies_ms": {"total_ms": 12.5},
        "tool_call_count": 1,
        "retrieval_count": 1,
    }


def frame(
    event: str,
    payload: dict[str, Any],
    sequence: int,
    *,
    elapsed_ms: float = 10.0,
    request_id: str = "req-ui",
) -> dict[str, Any]:
    return {
        "id": str(sequence),
        "event": event,
        "data": {
            "request_id": request_id,
            "sequence": sequence,
            "event_type": event,
            "timestamp": 1766500000.0,
            "elapsed_ms": elapsed_ms,
            "payload": payload,
        },
    }


def sse_body(frames: list[dict[str, Any]], *, include_heartbeat: bool = False) -> str:
    parts: list[str] = []
    for item in frames:
        parts.append(
            f"id: {item['id']}\n"
            f"event: {item['event']}\n"
            f"data: {json.dumps(item['data'], ensure_ascii=False)}\n\n"
        )
        if include_heartbeat:
            parts.append(": heartbeat\n\n")
    return "".join(parts)


def test_parse_sse_stream_supports_multiline_data_heartbeat_and_blank_frames() -> None:
    lines = [
        ": heartbeat",
        "id: 1",
        "event: started",
        "data: {",
        'data:   "value": 1',
        "data: }",
        "",
        "id: 2",
        "event: final",
        "data: {\"value\": 2}",
        "",
    ]
    heartbeats: list[str] = []
    events = list(parse_sse_stream(lines, on_heartbeat=heartbeats.append))
    assert heartbeats == ["heartbeat"]
    assert events == [
        {"id": "1", "event": "started", "data": {"value": 1}},
        {"id": "2", "event": "final", "data": {"value": 2}},
    ]


def test_parse_sse_stream_rejects_malformed_json_and_handles_crlf() -> None:
    with pytest.raises(ApiClientError):
        list(parse_sse_stream(["id: 1\r", "event: started\r", "data: not-json\r", "\r"]))
    events = list(
        parse_sse_stream(
            [
                "id: 1\r",
                "event: started\r",
                'data: {"a": 1}\r',
                "\r",
            ]
        )
    )
    assert events == [{"id": "1", "event": "started", "data": {"a": 1}}]


def test_api_client_stream_chat_and_stream_message() -> None:
    seen: list[tuple[str, str, dict[str, str], dict[str, Any] | None]] = []
    frames = [
        frame("started", {"mode": "efficient"}, 1),
        frame("final", make_response(), 2),
    ]
    body = sse_body(frames, include_heartbeat=True)

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8")) if request.content else None
        seen.append(
            (
                request.method,
                request.url.path,
                dict(request.headers),
                payload,
            )
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body.encode("utf-8"),
        )

    client = ApiClient(
        "http://api.test",
        timeout=30,
        transport=httpx.MockTransport(handler),
    )
    chat_events = list(client.stream_chat("问题", "efficient", "token-e0002"))
    message_events = list(client.stream_message("s-1", "追问", "token-e0002"))

    assert [item["event"] for item in chat_events] == ["started", "final"]
    assert [item["event"] for item in message_events] == ["started", "final"]
    assert [item[0:2] for item in seen] == [
        ("POST", "/api/v1/chat/stream"),
        ("POST", "/api/v1/sessions/s-1/messages/stream"),
    ]
    assert seen[0][2]["authorization"] == "Bearer token-e0002"
    assert seen[0][3] == {"question": "问题", "mode": "efficient"}
    assert seen[1][3] == {"question": "追问"}


@pytest.mark.parametrize(
    ("status_code", "error_type"),
    [
        (401, ApiAuthenticationError),
        (403, ApiAccessDeniedError),
        (422, ApiValidationError),
        (503, ApiServiceError),
    ],
)
def test_api_client_stream_http_errors_map_without_retry(
    status_code: int,
    error_type: type[Exception],
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            status_code,
            json={"detail": "SECRET_STACK"},
            headers={"X-Request-ID": "req-stream-error"},
        )

    client = ApiClient(
        "http://api.test",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(error_type) as exc:
        list(client.stream_message("s-1", "问题", "tok"))
    assert calls == 1
    assert exc.value.status_code == status_code
    assert "SECRET_STACK" not in str(exc.value)


def test_api_client_stream_timeout_maps_without_retry() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timeout secret", request=request)

    client = ApiClient(
        "http://api.test",
        timeout=1,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ApiTimeoutError):
        list(client.stream_chat("问题", "efficient", "tok"))
    assert calls == 1


class FakeStreamingApiClient:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.calls: list[tuple[str, Any]] = []
        self.frames: list[dict[str, Any]] = []
        self.stream_error: Exception | None = None
        self.stream_message_supported = True
        self.stream_chat_supported = False
        self.send_error: Exception | None = None
        self.session_counter = 0
        self.deleted: list[tuple[str, str]] = []
        self.preview_calls: list[tuple[str, str]] = []
        self.preview_payload: dict[str, Any] | None = None

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "service": "enterpriseagent-api"}

    def readiness(self, token: str) -> dict[str, Any]:
        return {
            "api": "ready",
            "mysql": "ready",
            "qdrant": "ready",
            "llm_configuration": "ready",
            "overall": "ready",
        }

    def me(self, token: str) -> dict[str, Any]:
        if token not in USERS:
            raise ApiAuthenticationError("认证失败")
        return USERS[token]

    def modes(self, token: str) -> dict[str, Any]:
        if token not in USERS:
            raise ApiAuthenticationError("认证失败")
        return DEFAULT_MODES

    def create_session(self, mode: str, token: str) -> dict[str, Any]:
        self.calls.append(("create_session", (mode, token)))
        self.session_counter += 1
        return {"session_id": f"s-{self.session_counter}", "mode": mode}

    def send_message(
        self,
        session_id: str,
        question: str,
        token: str,
    ) -> dict[str, Any]:
        self.calls.append(("send_message", (session_id, question, token)))
        if self.send_error:
            raise self.send_error
        return make_response(answer=f"非流式回答:{question}", session_id=session_id)

    def _stream_message(
        self,
        session_id: str,
        question: str,
        token: str,
        *,
        on_heartbeat: Any = None,
    ) -> Iterator[dict[str, Any]]:
        self.calls.append(("stream_message", (session_id, question, token)))
        if self.stream_error is not None:
            raise self.stream_error
        yield from self.frames

    def _stream_chat(
        self,
        question: str,
        mode: str,
        token: str,
        *,
        on_heartbeat: Any = None,
    ) -> Iterator[dict[str, Any]]:
        self.calls.append(("stream_chat", (question, mode, token)))
        if self.stream_error is not None:
            raise self.stream_error
        yield from self.frames

    def __getattr__(self, name: str) -> Any:
        if name == "stream_message" and self.stream_message_supported:
            return self._stream_message
        if name == "stream_chat" and self.stream_chat_supported:
            return self._stream_chat
        raise AttributeError(name)

    def citation_preview(self, citation_id: str, token: str) -> dict[str, Any]:
        self.preview_calls.append((citation_id, token))
        if token not in USERS:
            raise ApiAuthenticationError("认证失败")
        if self.preview_payload is not None:
            return self.preview_payload
        return {
            "citation_id": citation_id,
            "label": "C1",
            "document_id": "FIN-001",
            "title": "差旅制度",
            "version": "2.0",
            "source_format": "markdown",
            "preview_type": "markdown_section",
            "location": "章节：住宿标准 / 行 1-2",
            "highlight_applied": True,
            "blocks": [
                {
                    "kind": "paragraph",
                    "text": "流式引用原文预览",
                    "highlighted": True,
                }
            ],
        }

    def delete_session(self, session_id: str, token: str) -> None:
        self.calls.append(("delete_session", (session_id, token)))
        self.deleted.append((session_id, token))


def make_stream_client(
    monkeypatch: pytest.MonkeyPatch,
    fake: FakeStreamingApiClient,
) -> AppTest:
    monkeypatch.setattr(ui_app, "ApiClient", lambda base_url=None: fake)
    return AppTest.from_string(
        "from enterpriseagent.ui.app import main\nmain()\n",
        default_timeout=30,
    )


def login(at: AppTest, token: str = "token-e0002") -> AppTest:
    at.text_input(key="token_input").input(token)
    at.button(key="login_button").click()
    return at.run()


def all_text(at: AppTest) -> str:
    parts: list[str] = []
    for collection in (
        at.markdown,
        at.caption,
        at.info,
        at.warning,
        at.error,
        at.success,
        at.subheader,
        at.title,
    ):
        parts.extend(str(item.value) for item in collection)
    for table in at.table:
        parts.append(str(table.value))
    for expander in getattr(at, "expander", []):
        parts.append(str(getattr(expander, "label", expander)))
    return "\n".join(parts)


def test_streamlit_streaming_final_renders_once_with_citations_and_tool_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeStreamingApiClient("http://api.test")
    final_payload = make_response(
        answer="流式最终答案",
        citations=[
            {
                "label": "C1",
                "chunk_id": "chk-1",
                "document_id": "FIN-001",
                "title": "差旅制度",
                "section": "住宿标准",
                "version": "2.0",
            }
        ],
        tool_trace=[
            {
                "tool_name": "get_leave_balance",
                "status": "success",
                "purpose": "获取年假余额",
            }
        ],
    )
    fake.frames = [
        frame("started", {"mode": "efficient"}, 1),
        frame("route_started", {"mode": "efficient"}, 2),
        frame("route_finished", {"route": "knowledge", "status": "selected"}, 3),
        frame("node_started", {"node": "knowledge"}, 4),
        frame("tool_started", {"tool_name": "get_leave_balance"}, 5),
        frame("tool_finished", {"tool_name": "get_leave_balance", "status": "success"}, 6),
        frame("retrieval_started", {"mode": "advanced"}, 7),
        frame("retrieval_finished", {"status": "success", "returned_count": 2}, 8),
        frame("rerank_started", {"candidate_count": 2}, 9),
        frame("rerank_finished", {"status": "success"}, 10),
        frame("answer_started", {"path": "agentic"}, 11),
        frame("verification_started", {"path": "evidence_verifier"}, 12),
        frame("verification_finished", {"status": "passed"}, 13),
        frame("final", final_payload, 14),
    ]
    at = make_stream_client(monkeypatch, fake).run()
    login(at)
    at.text_area(key="question_input").input("流式问题")
    at.button(key="send_button").click()
    at.run()

    assert at.session_state["chat_messages"][0]["content"] == "流式问题"
    assert at.session_state["chat_messages"][1]["content"] == "流式最终答案"
    assert len(at.session_state["chat_messages"]) == 2
    assert [name for name, _ in fake.calls].count("stream_message") == 1
    assert [name for name, _ in fake.calls].count("send_message") == 0
    assert at.session_state["request_pending"] is False
    text = all_text(at)
    assert "流式最终答案" in text
    assert "C1" in text
    assert "get_leave_balance" in text
    assert "在线验证" in text
    assert "passed（通过；不代表答案绝对正确）" in text

    at.run()
    assert [name for name, _ in fake.calls].count("stream_message") == 1
    assert len(at.session_state["chat_messages"]) == 2


@pytest.mark.parametrize(
    ("terminal", "expected_text"),
    [
        ("cancelled", "请求已取消"),
        ("deadline_exceeded", "请求处理超时"),
        ("error", "请求执行失败"),
    ],
)
def test_streamlit_terminal_events_show_error_and_do_not_append(
    monkeypatch: pytest.MonkeyPatch,
    terminal: str,
    expected_text: str,
) -> None:
    fake = FakeStreamingApiClient("http://api.test")
    fake.frames = [
        frame("started", {"mode": "efficient"}, 1),
        frame(terminal, {"reason": terminal}, 2),
    ]
    at = make_stream_client(monkeypatch, fake).run()
    login(at)
    at.text_area(key="question_input").input("问题")
    at.button(key="send_button").click()
    at.run()

    assert at.session_state["chat_messages"] == []
    assert at.session_state["request_pending"] is False
    assert [name for name, _ in fake.calls].count("stream_message") == 1
    assert [name for name, _ in fake.calls].count("send_message") == 0
    assert expected_text in all_text(at)


def test_streamlit_missing_terminal_and_malformed_final_are_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeStreamingApiClient("http://api.test")
    fake.frames = [frame("started", {"mode": "efficient"}, 1)]
    at = make_stream_client(monkeypatch, fake).run()
    login(at)
    at.text_area(key="question_input").input("缺少终止")
    at.button(key="send_button").click()
    at.run()
    assert at.session_state["chat_messages"] == []
    assert "流式响应提前中断" in all_text(at)
    assert at.session_state["request_pending"] is False

    fake2 = FakeStreamingApiClient("http://api.test")
    fake2.frames = [
        frame("started", {"mode": "efficient"}, 1),
        frame("final", {"unexpected": True}, 2),
    ]
    at2 = make_stream_client(monkeypatch, fake2).run()
    login(at2)
    at2.text_area(key="question_input").input("异常最终")
    at2.button(key="send_button").click()
    at2.run()
    assert at2.session_state["chat_messages"] == []
    assert "流式最终结果格式异常" in all_text(at2)


@pytest.mark.parametrize(
    ("error", "expect_auth_cleared", "expect_conversation_cleared"),
    [
        (ApiAuthenticationError("认证失败", status_code=401), True, True),
        (ApiAccessDeniedError("无权访问", status_code=403), False, True),
        (ApiValidationError("参数错误", status_code=422), False, False),
        (ApiServiceError("服务异常", status_code=503), False, False),
        (ApiTimeoutError("请求超时"), False, False),
        (ApiClientError("连接中断"), False, False),
    ],
)
def test_streamlit_stream_exceptions_do_not_fallback_or_retry(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expect_auth_cleared: bool,
    expect_conversation_cleared: bool,
) -> None:
    fake = FakeStreamingApiClient("http://api.test")
    fake.stream_error = error
    at = make_stream_client(monkeypatch, fake).run()
    login(at)
    at.button(key="new_conversation_button").click()
    at.run()
    old_session = at.session_state["session_id"]
    at.text_area(key="question_input").input("异常问题")
    at.button(key="send_button").click()
    at.run()

    assert [name for name, _ in fake.calls].count("stream_message") == 1
    assert [name for name, _ in fake.calls].count("send_message") == 0
    assert at.session_state["request_pending"] is False
    assert at.session_state["chat_messages"] == []
    if expect_auth_cleared:
        assert at.session_state["user"] is None
        assert at.session_state["api_token"] == ""
    else:
        assert at.session_state["user"] is not None
    if expect_conversation_cleared:
        assert at.session_state["session_id"] is None
    else:
        assert at.session_state["session_id"] == old_session
    text = all_text(at)
    assert any(word in text for word in ("认证", "会话", "请求失败", "超时"))


def test_streamlit_can_switch_to_non_streaming_and_single_turn_stream_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeStreamingApiClient("http://api.test")
    fake.frames = [
        frame("started", {"mode": "efficient"}, 1),
        frame("final", make_response(answer="单轮流式答案", session_id=None), 2),
    ]
    at = make_stream_client(monkeypatch, fake).run()
    login(at)
    at.toggle(key="use_streaming").set_value(False)
    at.run()
    at.text_area(key="question_input").input("非流式问题")
    at.button(key="send_button").click()
    at.run()
    assert [name for name, _ in fake.calls].count("send_message") == 1
    assert [name for name, _ in fake.calls].count("stream_message") == 0
    assert "非流式回答:非流式问题" in all_text(at)

    fake2 = FakeStreamingApiClient("http://api.test")
    fake2.stream_message_supported = False
    fake2.stream_chat_supported = True
    fake2.frames = [
        frame("started", {"mode": "efficient"}, 1),
        frame("final", make_response(answer="单轮流式答案", session_id=None), 2),
    ]
    at2 = make_stream_client(monkeypatch, fake2).run()
    login(at2)
    at2.text_area(key="question_input").input("单轮流式问题")
    at2.button(key="send_button").click()
    at2.run()
    assert [name for name, _ in fake2.calls].count("stream_chat") == 1
    assert [name for name, _ in fake2.calls].count("create_session") == 0
    assert "单轮流式答案" in all_text(at2)


@pytest.mark.parametrize(
    "status",
    ["success", "insufficient_evidence", "permission_denied", "error"],
)
def test_streamlit_final_business_status_not_always_shown_as_success(
    monkeypatch: pytest.MonkeyPatch,
    status: str,
) -> None:
    fake = FakeStreamingApiClient("http://api.test")
    fake.frames = [
        frame("started", {"mode": "efficient"}, 1),
        frame(
            "final",
            make_response(
                status=status,
                answer=f"状态答案:{status}",
                verification_status="skipped",
            ),
            2,
        ),
    ]
    at = make_stream_client(monkeypatch, fake).run()
    login(at)
    at.text_area(key="question_input").input("状态问题")
    at.button(key="send_button").click()
    at.run()
    text = all_text(at)
    assert f"状态答案:{status}" in text
    assert {
        "success": "成功（success）",
        "insufficient_evidence": "证据不足（insufficient_evidence）",
        "permission_denied": "权限拒绝（permission_denied）",
        "error": "执行错误（error）",
    }[status] in text


def test_stream_progress_tracker_counts_duplicates_and_ignores_unknown_events() -> None:
    tracker = StreamProgressTracker()
    frames = [
        frame("started", {"mode": "verified"}, 1),
        frame("route_started", {"mode": "verified"}, 2),
        frame("route_finished", {"route": "agentic", "status": "selected"}, 3),
        frame("node_started", {"node": "decide"}, 4),
        frame("tool_started", {"tool_name": "get_leave_balance"}, 5),
        frame("tool_started", {"tool_name": "get_leave_balance"}, 6),
        frame("tool_finished", {"tool_name": "get_leave_balance", "status": "success"}, 7),
        frame("tool_finished", {"tool_name": "get_leave_balance", "status": "success"}, 8),
        frame("retrieval_started", {"mode": "advanced"}, 9),
        frame("rerank_started", {"candidate_count": 3}, 10),
        frame("rerank_finished", {"status": "success"}, 11),
        frame("retrieval_finished", {"status": "success", "returned_count": 2}, 12),
        frame("retrieval_started", {"mode": "advanced"}, 13),
        frame("retrieval_finished", {"status": "success", "returned_count": 1}, 14),
        frame("verification_started", {"path": "evidence_verifier"}, 15),
        frame("verification_finished", {"status": "passed"}, 16),
        frame("unknown_event", {"secret": "TOP_SECRET"}, 17),
        frame("final", make_response(answer="完成"), 18),
    ]
    descriptions = [tracker.apply(item) for item in frames]
    assert "开始处理请求（增强验证模式）" in descriptions
    assert any("开始调用工具：年假余额查询（第 2 次）" == item for item in descriptions)
    assert any("知识检索完成（第 2 次" in str(item) for item in descriptions)
    assert "开始重排检索结果（第 1 次，候选 3 条）" in descriptions
    assert "答案验证完成：通过" in descriptions
    assert tracker.terminal_event == "final"
    assert tracker.final_payload is not None
    detail = tracker.detail_markdown()
    assert "TOP_SECRET" not in detail
    assert "unknown_event" not in detail
    assert "第 2 次" in "\n".join(str(item) for item in descriptions)
    assert tracker.terminal_message("cancelled") == "请求已取消，未生成最终回答。"
    assert tracker.terminal_message("deadline_exceeded") == "请求处理超时，未生成最终回答。"


def test_streaming_final_citation_preview_does_not_resubmit_or_regenerate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeStreamingApiClient("http://api.test")
    final_payload = make_response(
        answer="流式最终答案",
        citations=[
            {
                "citation_id": "cit_s1",
                "label": "C1",
                "chunk_id": "chk-1",
                "document_id": "FIN-001",
                "title": "差旅制度",
                "section": "住宿标准",
                "version": "2.0",
            }
        ],
        tool_trace=[
            {
                "tool_name": "get_leave_balance",
                "status": "success",
                "purpose": "获取年假余额",
            }
        ],
    )
    fake.frames = [
        frame("started", {"mode": "efficient"}, 1),
        frame("final", final_payload, 2),
    ]
    at = make_stream_client(monkeypatch, fake).run()
    login(at)
    at.text_area(key="question_input").input("流式问题")
    at.button(key="send_button").click()
    at.run()
    assert [name for name, _ in fake.calls].count("stream_message") == 1
    assert len(at.session_state["chat_messages"]) == 2
    state_key = "msg-1|req-ui|cit_s1|C1|0"
    button_key = "cite_preview_btn_" + hashlib.sha256(
        state_key.encode("utf-8")
    ).hexdigest()[:16]
    at.button(key=button_key).click()
    at.run()
    assert fake.preview_calls == [("cit_s1", "token-e0002")]
    assert [name for name, _ in fake.calls].count("stream_message") == 1
    assert [name for name, _ in fake.calls].count("send_message") == 0
    assert len(at.session_state["chat_messages"]) == 2
    text = all_text(at)
    assert "流式引用原文预览" in text
    assert "get_leave_balance" in text
