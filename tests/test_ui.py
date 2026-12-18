"""Streamlit 前端交互测试与展示逻辑测试（Mock API，不调用真实模型）。"""

from __future__ import annotations

from typing import Any

from streamlit.testing.v1 import AppTest

from enterpriseagent.ui import app as ui_app
from enterpriseagent.ui.api_client import (
    ApiAuthenticationError,
    ApiClientError,
    ApiNotFoundError,
    ApiTimeoutError,
)
from enterpriseagent.ui.components import (
    ABLATION_ROWS,
    TEST_SYSTEM_ROWS,
    build_token_rows,
    format_latency,
    status_text,
    verification_text,
)

DEFAULT_MODES = {
    "default": "efficient",
    "modes": [
        {
            "name": "efficient",
            "label": "高效模式",
            "description": "自适应路由，适合日常问答与业务查询。",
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
            "description": "增加证据验证和其他优化，资源开销较高，不保证答案准确率更高。",
            "adaptive": True,
            "knowledge_mode": "naive",
            "enable_evidence_termination": True,
            "enable_evidence_verifier": True,
            "enable_planning_optimization": True,
            "enable_context_resolution": True,
        },
        {
            "name": "agentic",
            "label": "原始 Agentic 模式",
            "description": "原始 Agentic 执行链路，便于技术展示。",
            "adaptive": False,
            "knowledge_mode": None,
            "enable_evidence_termination": False,
            "enable_evidence_verifier": False,
            "enable_planning_optimization": False,
            "enable_context_resolution": False,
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
    token_usage: dict[str, int] | None = None,
    token_available: dict[str, bool] | None = None,
    latencies: dict[str, float] | None = None,
) -> dict[str, Any]:
    return {
        "request_id": "req-ui",
        "session_id": "s-1",
        "status": status,
        "answer": answer,
        "citations": citations or [],
        "initial_route": "agentic",
        "final_path": "agentic",
        "tool_trace": tool_trace or [],
        "verification_status": verification_status,
        "token_usage": token_usage
        if token_usage is not None
        else {"llm_total": 10, "route_native_total": 5, "verifier_total": 2},
        "token_usage_available": token_available
        if token_available is not None
        else {"llm_total": True, "route_native_total": False, "verifier_total": True},
        "latencies_ms": latencies or {"total_ms": 12.5},
        "tool_call_count": 1,
        "retrieval_count": 1,
    }


class FakeApiClient:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.health_error: Exception | None = None
        self.me_errors: dict[str, Exception] = {}
        self.create_error: Exception | None = None
        self.send_error: Exception | None = None
        self.delete_error: Exception | None = None
        self.responses: list[dict[str, Any]] = []
        self.calls: list[tuple[str, Any]] = []
        self.session_counter = 0
        self.deleted: list[tuple[str, str]] = []

    def health(self) -> dict[str, Any]:
        self.calls.append(("health", None))
        if self.health_error:
            raise self.health_error
        return {"status": "ok", "service": "enterpriseagent-api"}

    def me(self, token: str) -> dict[str, Any]:
        self.calls.append(("me", token))
        if token in self.me_errors:
            raise self.me_errors[token]
        if token not in USERS:
            raise ApiAuthenticationError("认证失败")
        return USERS[token]

    def modes(self, token: str) -> dict[str, Any]:
        self.calls.append(("modes", token))
        if token not in USERS:
            raise ApiAuthenticationError("认证失败")
        return DEFAULT_MODES

    def create_session(self, mode: str, token: str) -> dict[str, Any]:
        self.calls.append(("create_session", (mode, token)))
        if self.create_error:
            raise self.create_error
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
        if self.responses:
            return self.responses.pop(0)
        return make_response(answer=f"回答:{question}")

    def delete_session(self, session_id: str, token: str) -> None:
        self.calls.append(("delete_session", (session_id, token)))
        self.deleted.append((session_id, token))
        if self.delete_error:
            raise self.delete_error


def make_app(monkeypatch, fake: FakeApiClient) -> AppTest:
    monkeypatch.setattr(ui_app, "ApiClient", lambda base_url=None: fake)
    return AppTest.from_string(
        "from enterpriseagent.ui.app import main\nmain()\n",
        default_timeout=15,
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
    return "\n".join(parts)


def test_login_failure_shows_error_and_keeps_no_identity(monkeypatch) -> None:
    fake = FakeApiClient("http://api.test")
    fake.me_errors["bad-token"] = ApiAuthenticationError("认证失败")
    at = make_app(monkeypatch, fake).run()
    at.text_input(key="token_input").input("bad-token")
    at.button(key="login_button").click()
    at.run()
    assert any("认证失败" in str(item.value) for item in at.error)
    assert at.session_state["user"] is None
    assert at.session_state["api_token"] == ""
    assert at.session_state["chat_messages"] == []


def test_login_success_shows_identity_sidebar_and_experiments(monkeypatch) -> None:
    fake = FakeApiClient("http://api.test")
    at = make_app(monkeypatch, fake).run()
    login(at)
    assert at.session_state["user"]["employee_id"] == "E0002"
    text = all_text(at)
    assert "E0002" in text
    assert "employee" in text
    assert "hr" in text
    assert "高效模式" in text
    assert "增强验证模式" in text
    assert "原始 Agentic" in text
    assert at.selectbox(key="mode_widget").value == "efficient"
    # 独立实验结果 Tab 展示冻结结果与明确边界
    assert "51/70" in text or "72.9%" in text
    assert any("51/70" in str(row) for row in [TEST_SYSTEM_ROWS] + [item.value for item in at.table])
    assert any("24/30" in str(row) for row in [ABLATION_ROWS] + [item.value for item in at.table])
    assert "不是优化后独立 Test 准确率" in text


def test_new_conversation_single_and_multi_turn_renders_and_avoids_duplicate_submit(
    monkeypatch,
) -> None:
    fake = FakeApiClient("http://api.test")
    fake.responses = [
        make_response(
            answer="第一轮答案",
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
                {"tool_name": "get_leave_balance", "status": "success", "purpose": "获取年假余额"}
            ],
        ),
        make_response(answer="第二轮答案", verification_status="skipped"),
    ]
    at = make_app(monkeypatch, fake).run()
    login(at)
    at.button(key="new_conversation_button").click()
    at.run()
    assert at.session_state["session_id"] == "s-1"
    assert any(name == "create_session" for name, _ in fake.calls)
    at.text_area(key="question_input").input("第一轮问题")
    at.button(key="send_button").click()
    at.run()
    assert [name for name, _ in fake.calls].count("send_message") == 1
    assert len(at.session_state["chat_messages"]) == 2
    assert at.session_state["chat_messages"][0]["content"] == "第一轮问题"
    assert at.session_state["chat_messages"][1]["content"] == "第一轮答案"
    text = all_text(at)
    assert "第一轮答案" in text
    assert "C1" in text
    assert "get_leave_balance" in text
    assert "在线验证" in text
    # Token 缺失/不可用不能显示为 0
    assert "不可用" in text
    # 额外 rerun 不应重复提交同一消息
    at.run()
    assert [name for name, _ in fake.calls].count("send_message") == 1
    assert len(at.session_state["chat_messages"]) == 2

    at.text_area(key="question_input").input("第二轮问题")
    at.button(key="send_button").click()
    at.run()
    assert [name for name, _ in fake.calls].count("send_message") == 2
    assert len(at.session_state["chat_messages"]) == 4
    text = all_text(at)
    assert "第二轮答案" in text
    assert "skipped（未执行/跳过，不代表验证通过）" in text


def test_mode_switch_creates_new_session_and_clears_local_history(monkeypatch) -> None:
    fake = FakeApiClient("http://api.test")
    at = make_app(monkeypatch, fake).run()
    login(at)
    at.button(key="new_conversation_button").click()
    at.run()
    first_session = at.session_state["session_id"]
    at.text_area(key="question_input").input("问题")
    at.button(key="send_button").click()
    at.run()
    assert len(at.session_state["chat_messages"]) == 2
    at.selectbox(key="mode_widget").select("verified")
    at.run()
    assert at.session_state["mode"] == "verified"
    assert at.session_state["session_id"] == "s-2"
    assert at.session_state["chat_messages"] == []
    assert (first_session, "token-e0002") in fake.deleted
    assert ("create_session", ("verified", "token-e0002")) in fake.calls


def test_user_switch_clears_old_session_and_chat(monkeypatch) -> None:
    fake = FakeApiClient("http://api.test")
    fake.responses = [make_response(answer="旧用户答案")]
    at = make_app(monkeypatch, fake).run()
    login(at)
    at.button(key="new_conversation_button").click()
    at.run()
    old_session = at.session_state["session_id"]
    at.text_area(key="question_input").input("旧问题")
    at.button(key="send_button").click()
    at.run()
    assert len(at.session_state["chat_messages"]) == 2
    at.text_input(key="token_input").input("token-e0018")
    at.button(key="login_button").click()
    at.run()
    assert at.session_state["user"]["employee_id"] == "E0018"
    assert at.session_state["chat_messages"] == []
    assert at.session_state["session_id"] is None
    assert (old_session, "token-e0002") in fake.deleted
    assert "旧用户答案" not in all_text(at)


def test_session_expired_and_timeout_do_not_fake_success(monkeypatch) -> None:
    fake = FakeApiClient("http://api.test")
    at = make_app(monkeypatch, fake).run()
    login(at)
    at.button(key="new_conversation_button").click()
    at.run()
    fake.send_error = ApiNotFoundError("会话不存在或已过期", status_code=404)
    at.text_area(key="question_input").input("过期问题")
    at.button(key="send_button").click()
    at.run()
    assert at.session_state["session_id"] is None
    assert at.session_state["chat_messages"] == []
    assert any("会话已过期" in str(item.value) for item in at.error)
    assert "过期问题" not in all_text(at)

    fake.send_error = ApiTimeoutError("请求超时，请稍后手动重试")
    at.text_area(key="question_input").input("超时问题")
    at.button(key="send_button").click()
    at.run()
    assert at.session_state["chat_messages"] == []
    assert any("超时" in str(item.value) for item in at.error)
    assert [name for name, _ in fake.calls].count("send_message") == 2


def test_logout_clears_credentials_session_and_messages(monkeypatch) -> None:
    fake = FakeApiClient("http://api.test")
    at = make_app(monkeypatch, fake).run()
    login(at)
    at.button(key="new_conversation_button").click()
    at.run()
    session = at.session_state["session_id"]
    at.text_area(key="question_input").input("退出前问题")
    at.button(key="send_button").click()
    at.run()
    at.button(key="logout_button").click()
    at.run()
    assert at.session_state["user"] is None
    assert at.session_state["api_token"] == ""
    assert at.session_state["session_id"] is None
    assert at.session_state["chat_messages"] == []
    assert (session, "token-e0002") in fake.deleted
    assert at.text_input(key="token_input").value == ""


def test_business_status_verifier_tokens_and_empty_citations_display(monkeypatch) -> None:
    fake = FakeApiClient("http://api.test")
    fake.responses = [
        make_response(
            status="permission_denied",
            answer="当前身份无权访问该业务数据。",
            verification_status="skipped",
            citations=[],
            token_usage={},
            token_available={},
            latencies={},
        )
    ]
    at = make_app(monkeypatch, fake).run()
    login(at)
    at.button(key="new_conversation_button").click()
    at.run()
    at.text_area(key="question_input").input("越权问题")
    at.button(key="send_button").click()
    at.run()
    text = all_text(at)
    assert "权限拒绝（permission_denied）" in text
    assert "skipped（未执行/跳过，不代表验证通过）" in text
    assert "无知识引用" in text
    assert "Token 统计不可用" in text
    assert "不可用" in text


def test_component_helpers_cover_statuses_verifier_and_token_availability() -> None:
    assert "success" in status_text("success")
    assert "权限拒绝" in status_text("permission_denied")
    assert "证据不足" in status_text("insufficient_evidence")
    assert "未找到记录" in status_text("not_found")
    assert "需要澄清" in status_text("clarification_required")
    assert "预算耗尽" in status_text("budget_exhausted")
    assert "执行错误" in status_text("error")
    assert "不代表验证通过" in verification_text("skipped")
    assert "不代表答案绝对正确" in verification_text("passed")
    assert "未启用" in verification_text(None)
    rows = build_token_rows(
        {"llm_total": 10, "verifier_total": 0},
        {"llm_total": True, "verifier_total": False},
    )
    assert rows[0]["Token"] == "10"
    assert rows[0]["可用性"] == "可用"
    assert rows[1]["Token"] == "不可用"
    assert rows[1]["可用性"] == "不可用/缺失"
    assert build_token_rows({}, {}) == []
    assert format_latency({"total_ms": 12.34}) == "12.3ms"
    assert format_latency({}) == "不可用"
    assert format_latency({"total_ms": "bad"}) == "不可用"


def test_helper_api_errors_are_rendered_without_sensitive_text(monkeypatch) -> None:
    fake = FakeApiClient("http://api.test")
    at = make_app(monkeypatch, fake).run()
    login(at)
    fake.send_error = ApiClientError("SECRET_INTERNAL", status_code=500)
    at.text_area(key="question_input").input("触发错误")
    at.button(key="send_button").click()
    at.run()
    assert any("请求失败" in str(item.value) for item in at.error)
    assert "SECRET_INTERNAL" not in all_text(at)
