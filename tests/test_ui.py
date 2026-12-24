"""Streamlit 前端交互测试与展示逻辑测试（Mock API，不调用真实模型）。"""

from __future__ import annotations

import hashlib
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
    build_token_rows,
    format_latency,
    status_text,
    verification_state,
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
    agent_diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    response = {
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
    if agent_diagnostics is not None:
        response["agent_diagnostics"] = agent_diagnostics
    return response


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
        self.readiness_payload: dict[str, Any] = {
            "api": "ready",
            "mysql": "ready",
            "qdrant": "ready",
            "llm_configuration": "ready",
            "overall": "ready",
        }
        self.readiness_error: Exception | None = None
        self.preview_error: Exception | None = None
        self.preview_payloads: dict[str, dict[str, Any]] = {}
        self.preview_calls: list[tuple[str, str]] = []

    def health(self) -> dict[str, Any]:
        self.calls.append(("health", None))
        if self.health_error:
            raise self.health_error
        return {"status": "ok", "service": "enterpriseagent-api"}

    def readiness(self, token: str) -> dict[str, Any]:
        self.calls.append(("readiness", token))
        if token not in USERS:
            raise ApiAuthenticationError("认证失败")
        if self.readiness_error is not None:
            raise self.readiness_error
        return self.readiness_payload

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

    def citation_preview(self, citation_id: str, token: str) -> dict[str, Any]:
        self.calls.append(("citation_preview", (citation_id, token)))
        self.preview_calls.append((citation_id, token))
        if token not in USERS:
            raise ApiAuthenticationError("认证失败")
        if self.preview_error:
            raise self.preview_error
        return self.preview_payloads.get(citation_id) or {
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
                    "kind": "heading",
                    "text": "住宿标准",
                    "highlighted": False,
                },
                {
                    "kind": "paragraph",
                    "text": "北京住宿标准 400 元",
                    "highlighted": True,
                },
            ],
        }

    def delete_session(self, session_id: str, token: str) -> None:
        self.calls.append(("delete_session", (session_id, token)))
        self.deleted.append((session_id, token))
        if self.delete_error:
            raise self.delete_error


def make_app(monkeypatch, fake: FakeApiClient) -> AppTest:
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


def test_login_success_shows_identity_sidebar(monkeypatch) -> None:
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
    assert "skipped（功能已启用但本次跳过，未执行验证，不代表通过）" in text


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
    assert "skipped（功能已启用但本次跳过，未执行验证，不代表通过）" in text
    # 产品化展示：空引用、无数据 Token/耗时指标不再占用主界面
    assert "无知识引用" not in text
    assert "Token 统计不可用" not in text
    assert "知识引用（0）" not in text


def test_component_helpers_cover_statuses_verifier_and_token_availability() -> None:
    assert "success" in status_text("success")
    assert "权限拒绝" in status_text("permission_denied")
    assert "证据不足" in status_text("insufficient_evidence")
    assert "未找到记录" in status_text("not_found")
    assert "需要澄清" in status_text("clarification_required")
    assert "预算耗尽" in status_text("budget_exhausted")
    assert "执行错误" in status_text("error")
    assert "不代表通过" in verification_text("skipped")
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


def test_agent_diagnostics_panel_and_old_api_compatibility(monkeypatch) -> None:
    diagnostics = {
        "iterations": 3,
        "router_calls": 1,
        "router_latency_ms": 123.4,
        "termination_reason": "evidence_sufficient",
        "early_termination_triggered": False,
        "repeated_retrieval_count": 1,
        "no_progress_count": 2,
        "requested_tool_call_count": 3,
        "executed_tool_call_count": 2,
        "skipped_tool_call_count": 1,
        "duplicate_tool_call_count": 0,
        "requested_retrieval_count": 2,
        "verifier_calls": 1,
        "verifier_latency_ms": 45.6,
        "contradiction_count": 0,
        "unsupported_claim_count": 0,
        "repair_attempted": False,
        "repair_success": False,
        "evidence_stats": {"retrieved_knowledge_chunks": 3},
        "evidence_gain": {
            "knowledge_retrieval_attempts": 2,
            "new_chunks": 1,
            "duplicate_chunks": 1,
            "suppressed_retrieval_count": 1,
            "business_new_facts": 2,
            "business_duplicate_facts": 0,
            "business_failed_queries": 0,
        },
    }
    fake = FakeApiClient("http://api.test")
    fake.responses = [
        make_response(
            answer="诊断答案",
            agent_diagnostics=diagnostics,
            tool_trace=[
                {"tool_name": "get_leave_balance", "status": "success", "purpose": "获取年假余额"}
            ],
        )
    ]
    at = make_app(monkeypatch, fake).run()
    login(at)
    at.button(key="new_conversation_button").click()
    at.run()
    at.text_area(key="question_input").input("诊断问题")
    at.button(key="send_button").click()
    at.run()
    text = all_text(at)
    assert "Agent 运行详情" in text
    assert "路由路径：agentic → agentic" in text
    assert "决策轮数" in text
    assert "工具请求/执行/跳过/重复" in text
    assert "3 / 2 / 1 / 0" in text
    assert "证据增益计数" in text
    assert "在线验证（Verifier）" in text
    assert "证据充分（evidence_sufficient）" in text
    assert "passed（通过；不代表答案绝对正确）" in text
    assert "不可用" in text or "未启用" in text

    # 旧版 API 缺少 agent_diagnostics 时保持兼容，不崩溃且仍展示 Token/耗时
    fake_old = FakeApiClient("http://api.test")
    fake_old.responses = [make_response(answer="旧接口答案")]
    at_old = make_app(monkeypatch, fake_old).run()
    login(at_old)
    at_old.button(key="new_conversation_button").click()
    at_old.run()
    at_old.text_area(key="question_input").input("旧接口问题")
    at_old.button(key="send_button").click()
    at_old.run()
    old_text = all_text(at_old)
    assert "旧接口答案" in old_text
    assert "当前 API 未返回 Agent 运行详情（旧版接口兼容模式）" in old_text
    assert "Token 使用（分阶段，不重复累加）" in old_text


def test_agent_diagnostics_permission_denied_not_shown_as_verifier_passed(
    monkeypatch,
) -> None:
    fake = FakeApiClient("http://api.test")
    fake.responses = [
        make_response(
            status="permission_denied",
            answer="当前身份无权访问该业务数据。",
            verification_status="skipped",
            agent_diagnostics={
                "iterations": 0,
                "verifier_calls": None,
                "verifier_latency_ms": None,
                "repair_attempted": None,
                "repair_success": None,
                "termination_reason": "permission_denied",
                "early_termination_triggered": False,
                "evidence_gain": None,
                "evidence_stats": None,
            },
        )
    ]
    at = make_app(monkeypatch, fake).run()
    login(at)
    at.button(key="new_conversation_button").click()
    at.run()
    at.text_area(key="question_input").input("越权诊断")
    at.button(key="send_button").click()
    at.run()
    text = all_text(at)
    assert "权限拒绝（permission_denied）" in text
    assert "skipped（功能已启用但本次跳过，未执行验证，不代表通过）" in text
    assert "权限拒绝（permission_denied）" in text
    assert "passed（通过" not in text
    assert "未启用" in text


def test_verification_skipped_semantics_distinguish_disabled_skipped_executed_failed(
) -> None:
    assert verification_state(None) == "disabled"
    assert "未启用" in verification_text(None)
    assert verification_state("skipped") == "skipped"
    skipped_text = verification_text("skipped")
    assert "功能已启用但本次跳过" in skipped_text
    assert "未执行验证" in skipped_text
    assert "不代表通过" in skipped_text
    for status in ("passed", "repaired", "blocked", "uncertain"):
        assert verification_state(status) == "executed"
        assert "未知状态" not in verification_text(status)
        assert "未启用" not in verification_text(status)
    assert verification_state("error") == "error"
    assert "失败" in verification_text("error") or "异常" in verification_text("error")
    assert verification_state("SECRET_UNKNOWN_STATUS") == "unknown"
    unknown_text = verification_text("SECRET_UNKNOWN_STATUS")
    assert "未知状态" in unknown_text
    assert "SECRET_UNKNOWN_STATUS" not in unknown_text


def test_readiness_sidebar_requires_auth_and_manual_refresh(monkeypatch) -> None:
    fake = FakeApiClient("http://api.test")
    fake.readiness_payload = {
        "api": "ready",
        "mysql": "ready",
        "qdrant": "unavailable",
        "llm_configuration": "ready",
        "overall": "degraded",
    }
    at = make_app(monkeypatch, fake).run()
    assert "服务就绪状态" not in all_text(at)
    assert not any(name == "readiness" for name, _ in fake.calls)

    login(at)
    text = all_text(at)
    assert "服务就绪状态" in text
    assert "API：未检查" in text
    assert "MySQL：未检查" in text
    assert "Qdrant：未检查" in text
    assert "LLM 配置：未检查" in text
    assert not any(name == "readiness" for name, _ in fake.calls)

    at.button(key="refresh_readiness_button").click()
    at.run()
    text = all_text(at)
    assert "API：就绪" in text
    assert "MySQL：就绪" in text
    assert "Qdrant：不可用" in text
    assert "LLM 配置：就绪" in text
    assert "整体状态：降级" in text
    assert [name for name, _ in fake.calls].count("readiness") == 1

    # 普通 rerun 不重复探测
    at.run()
    assert [name for name, _ in fake.calls].count("readiness") == 1
    assert "Qdrant：不可用" in all_text(at)

    # 手动刷新再次调用并更新状态
    fake.readiness_payload = {
        "api": "ready",
        "mysql": "unavailable",
        "qdrant": "ready",
        "llm_configuration": "unavailable",
        "overall": "degraded",
    }
    at.button(key="refresh_readiness_button").click()
    at.run()
    assert [name for name, _ in fake.calls].count("readiness") == 2
    text = all_text(at)
    assert "MySQL：不可用" in text
    assert "Qdrant：就绪" in text
    assert "LLM 配置：不可用" in text


def test_readiness_refresh_failure_shows_unavailable_without_leaking_details(
    monkeypatch,
) -> None:
    fake = FakeApiClient("http://api.test")
    at = make_app(monkeypatch, fake).run()
    login(at)
    fake.readiness_error = ApiClientError("SECRET_READINESS_FAILURE", status_code=500)
    at.button(key="refresh_readiness_button").click()
    at.run()
    text = all_text(at)
    assert "API：不可用" in text
    assert "MySQL：未检查" in text
    assert "Qdrant：未检查" in text
    assert "LLM 配置：未检查" in text
    assert "整体状态：不可用" in text
    assert "SECRET_READINESS_FAILURE" not in text


def test_readiness_cleared_on_logout_and_user_switch(monkeypatch) -> None:
    fake = FakeApiClient("http://api.test")
    at = make_app(monkeypatch, fake).run()
    login(at)
    at.button(key="refresh_readiness_button").click()
    at.run()
    assert at.session_state["readiness"]["overall"] == "ready"
    at.button(key="logout_button").click()
    at.run()
    assert at.session_state["readiness"] is None
    assert "服务就绪状态" not in all_text(at)

    login(at)
    at.button(key="refresh_readiness_button").click()
    at.run()
    assert at.session_state["readiness"]["overall"] == "ready"
    at.text_input(key="token_input").input("token-e0018")
    at.button(key="login_button").click()
    at.run()
    assert at.session_state["user"]["employee_id"] == "E0018"
    assert at.session_state["readiness"] is None
    assert "API：未检查" in all_text(at)


def _citation_preview_button_key(
    *,
    message_index: int,
    request_id: str,
    citation_id: str,
    label: str,
    item_index: int,
) -> str:
    state_key = (
        f"msg-{message_index}|{request_id}|{citation_id}|{label}|{item_index}"
    )
    return "cite_preview_btn_" + hashlib.sha256(
        state_key.encode("utf-8")
    ).hexdigest()[:16]


def test_clickable_citations_preview_switching_history_without_resubmit(
    monkeypatch,
) -> None:
    fake = FakeApiClient("http://api.test")
    fake.responses = [
        make_response(
            answer="第一轮答案",
            citations=[
                {
                    "citation_id": "cit_c1",
                    "label": "C1",
                    "chunk_id": "chk-1",
                    "document_id": "FIN-001",
                    "title": "差旅制度",
                    "section": "住宿标准",
                    "version": "2.0",
                    "source_format": "xlsx",
                    "sheet_name": "住宿标准",
                    "cell_range": "A1:E5",
                },
                {
                    "citation_id": "cit_c2",
                    "label": "C2",
                    "chunk_id": "chk-2",
                    "document_id": "FIN-001",
                    "title": "差旅制度",
                    "section": "金额计算规则",
                    "version": "2.0",
                },
            ],
        )
    ]
    fake.preview_payloads = {
        "cit_c1": {
            "citation_id": "cit_c1",
            "label": "C1",
            "document_id": "FIN-001",
            "title": "差旅制度",
            "version": "2.0",
            "source_format": "xlsx",
            "preview_type": "xlsx_sheet",
            "location": "工作表 住宿标准 / 单元格 A1:E5",
            "sheet_name": "住宿标准",
            "cell_range": "A1:E5",
            "highlight_applied": True,
            "table": {
                "sheet_name": "住宿标准",
                "rows": [["城市", "P1"], ["北京", "400"]],
                "row_labels": ["1", "2"],
                "col_labels": ["A", "B"],
                "highlight_rows": [0, 1],
                "highlight_cols": [0, 1],
                "truncated": False,
            },
        },
        "cit_c2": {
            "citation_id": "cit_c2",
            "label": "C2",
            "document_id": "FIN-001",
            "title": "差旅制度",
            "version": "2.0",
            "source_format": "markdown",
            "preview_type": "markdown_section",
            "location": "章节：金额计算规则 / 行 6-8",
            "highlight_applied": True,
            "blocks": [
                {
                    "kind": "paragraph",
                    "text": "第二引用唯一原文文本",
                    "highlighted": True,
                }
            ],
        },
    }
    at = make_app(monkeypatch, fake).run()
    login(at)
    at.button(key="new_conversation_button").click()
    at.run()
    at.text_area(key="question_input").input("第一轮问题")
    at.button(key="send_button").click()
    at.run()
    assert [name for name, _ in fake.calls].count("send_message") == 1
    assert len(at.session_state["chat_messages"]) == 2

    key_c1 = _citation_preview_button_key(
        message_index=1,
        request_id="req-ui",
        citation_id="cit_c1",
        label="C1",
        item_index=0,
    )
    at.button(key=key_c1).click()
    at.run()
    assert fake.preview_calls == [("cit_c1", "token-e0002")]
    assert [name for name, _ in fake.calls].count("send_message") == 1
    assert len(at.session_state["chat_messages"]) == 2
    text = all_text(at)
    assert "引用原文预览" in text
    assert "工作表：住宿标准" in text
    assert "单元格：A1:E5" in text
    assert "北京" in text
    assert "400" in text
    assert at.session_state["session_id"] is not None
    assert at.session_state["citation_preview_state"]["key"].endswith(
        "|cit_c1|C1|0"
    )

    key_c2 = _citation_preview_button_key(
        message_index=1,
        request_id="req-ui",
        citation_id="cit_c2",
        label="C2",
        item_index=1,
    )
    at.button(key=key_c2).click()
    at.run()
    assert fake.preview_calls[-1] == ("cit_c2", "token-e0002")
    assert [name for name, _ in fake.calls].count("send_message") == 1
    text = all_text(at)
    assert "第二引用唯一原文文本" in text
    assert "工作表：住宿标准" not in text

    # 历史回答引用仍可点击，查看预览不会重复提交问题
    fake.responses.append(
        make_response(
            answer="第二轮答案",
            citations=[
                {
                    "citation_id": "cit_c3",
                    "label": "C1",
                    "chunk_id": "chk-3",
                    "document_id": "FIN-001",
                    "title": "差旅制度",
                    "section": "制度目的",
                    "version": "2.0",
                }
            ],
        )
    )
    at.text_area(key="question_input").input("第二轮问题")
    at.button(key="send_button").click()
    at.run()
    assert [name for name, _ in fake.calls].count("send_message") == 2
    assert len(at.session_state["chat_messages"]) == 4
    at.button(key=key_c1).click()
    at.run()
    assert fake.preview_calls[-1] == ("cit_c1", "token-e0002")
    assert [name for name, _ in fake.calls].count("send_message") == 2
    assert "引用原文预览：[C1]" in all_text(at)


def test_citation_preview_error_and_user_switch_clears_state(monkeypatch) -> None:
    fake = FakeApiClient("http://api.test")
    fake.responses = [
        make_response(
            answer="第一轮答案",
            citations=[
                {
                    "citation_id": "cit_c1",
                    "label": "C1",
                    "chunk_id": "chk-1",
                    "document_id": "FIN-001",
                    "title": "差旅制度",
                    "section": "住宿标准",
                    "version": "2.0",
                }
            ],
        )
    ]
    at = make_app(monkeypatch, fake).run()
    login(at)
    at.button(key="new_conversation_button").click()
    at.run()
    at.text_area(key="question_input").input("问题")
    at.button(key="send_button").click()
    at.run()
    key_c1 = _citation_preview_button_key(
        message_index=1,
        request_id="req-ui",
        citation_id="cit_c1",
        label="C1",
        item_index=0,
    )
    fake.preview_error = ApiNotFoundError(
        "引用预览已过期或不存在，请重新提问获取最新引用"
    )
    at.button(key=key_c1).click()
    at.run()
    assert any(
        "引用预览已过期或不存在" in str(item.value)
        for item in at.error
    )
    assert [name for name, _ in fake.calls].count("send_message") == 1

    fake.preview_error = None
    at.button(key=key_c1).click()
    at.run()
    assert at.session_state["citation_preview_state"] is not None
    assert "北京住宿标准 400 元" in all_text(at)

    # 切换用户必须清理预览状态与本地对话，避免跨用户残留
    at.text_input(key="token_input").input("token-e0018")
    at.button(key="login_button").click()
    at.run()
    assert at.session_state["user"]["employee_id"] == "E0018"
    assert at.session_state["citation_preview_state"] is None
    assert at.session_state["chat_messages"] == []
    # 再次切回并确认旧引用按钮不会请求预览
    at.text_input(key="token_input").input("token-e0002")
    at.button(key="login_button").click()
    at.run()
    fake.preview_calls.clear()
    assert at.session_state["citation_preview_state"] is None
    assert fake.preview_calls == []


def test_logout_clears_citation_preview_state(monkeypatch) -> None:
    fake = FakeApiClient("http://api.test")
    at = make_app(monkeypatch, fake).run()
    login(at)
    at.session_state["citation_preview_state"] = {
        "key": "x",
        "payload": {"label": "C1"},
    }
    at.button(key="logout_button").click()
    at.run()
    assert at.session_state["citation_preview_state"] is None
