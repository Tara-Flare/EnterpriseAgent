"""FastAPI 接口、认证、模式映射、脱敏与错误处理测试。"""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from enterpriseagent.api.app import create_app
from enterpriseagent.api.dependencies import ApiAuthConfig, parse_api_tokens
from enterpriseagent.api.schemas import ModeName
from enterpriseagent.api.service import (
    ApiAuthenticationError,
    ApiService,
    InfrastructureError,
    build_chat_response,
)
from enterpriseagent.config import Settings
from enterpriseagent.rag.schemas import CitationRef
from enterpriseagent.schemas.agent import AgentIntent, AgentResult, AgentStatus
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.tools.business import BusinessRecordNotFound, UserContext

USER = UserContext(
    employee_id="E0002",
    role=Role.EMPLOYEE,
    department=DepartmentId.HR,
)


def make_settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key="sk-test",
        llm_base_url="https://api.example.com",
        llm_model="test-model",
        embedding_dimension=4,
        final_top_k=5,
    )


def make_result(
    *,
    status: AgentStatus = AgentStatus.SUCCESS,
    answer: str = "测试答案",
) -> AgentResult:
    return AgentResult(
        status=status,
        question="测试问题",
        intent=AgentIntent.AGENTIC,
        answer=answer,
        citations=[
            CitationRef(
                label="C1",
                chunk_id="chk-1",
                document_id="FIN-001",
                title="差旅费用管理制度",
                section="二、住宿标准",
                version="2.0",
                source_path="data/documents/finance/FIN-001_v2.0.md",
                char_start=0,
                char_end=10,
                line_start=1,
                line_end=1,
            )
        ],
        tool_call_purposes=[
            {
                "tool_name": "get_leave_balance",
                "purpose": "获取年假余额",
                "status": "success",
                "result": "TOP_SECRET_TOOL_RESULT",
            }
        ],
        tool_result={"secret": "TOP_SECRET_TOOL_RESULT"},
        business_evidence=[{"result": {"secret": "TOP_SECRET_BUSINESS"}}],
        route_reason="TOP_SECRET_ROUTE_REASON",
        execution_trace=[
            {
                "node": "execute_tools",
                "tool_name": "get_leave_balance",
                "status": "success",
                "arguments": {"employee_id": "E0094"},
                "result": "TOP_SECRET_TRACE",
            }
        ],
        error=None,
        initial_route="single",
        final_path="single",
        verification_status="passed",
        token_usage={"llm_total": 12},
        token_usage_available={"llm_total": True},
        latencies_ms={"total_ms": 10.5},
        tool_call_count=1,
        retrieval_count=0,
    )


class FakeService:
    def __init__(self, result: AgentResult | None = None) -> None:
        self.result = result or make_result()
        self.chat_calls: list[tuple[str, str, str, str]] = []
        self.identity_calls: list[str] = []
        self.failure: Exception | None = None
        self.session_result: AgentResult | None = None
        self.deleted: list[tuple[str, str, str]] = []

    def get_identity(self, employee_id: str) -> UserContext:
        self.identity_calls.append(employee_id)
        if self.failure is not None:
            raise self.failure
        return UserContext(
            employee_id=employee_id,
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        )

    def chat(self, question: str, mode: str, employee_id: str, request_id: str):
        self.chat_calls.append((question, mode, employee_id, request_id))
        if self.failure is not None:
            raise self.failure
        return self.result

    def create_session(self, mode: str, employee_id: str, request_id: str):
        if self.failure is not None:
            raise self.failure
        return SimpleNamespace(
            session_id="session-test-1",
            mode=ModeName(mode),
        )

    def ask_session(self, session_id: str, question: str, employee_id: str, request_id: str):
        if self.failure is not None:
            raise self.failure
        return self.session_result or self.result, SimpleNamespace(
            session_id=session_id,
            mode=ModeName.EFFICIENT,
        )

    def delete_session(self, session_id: str, employee_id: str, request_id: str) -> None:
        if self.failure is not None:
            raise self.failure
        self.deleted.append((session_id, employee_id, request_id))


AUTH = ApiAuthConfig({"token-e0002": "E0002", "token-e0018": "E0018"})


def client_for(service: FakeService | None = None, *, auth: ApiAuthConfig = AUTH) -> TestClient:
    return TestClient(create_app(service=service or FakeService(), auth_config=auth))


def test_health_is_public_and_protected_endpoints_require_bearer() -> None:
    service = FakeService()
    with client_for(service) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        unauthorized = client.get("/api/v1/me")
        assert unauthorized.status_code == 401
        assert unauthorized.headers.get("www-authenticate") == "Bearer"

        bad = client.get("/api/v1/me", headers={"Authorization": "Bearer invalid"})
        assert bad.status_code == 401

        modes_unauthorized = client.get("/api/v1/modes")
        assert modes_unauthorized.status_code == 401

        me = client.get(
            "/api/v1/me",
            headers={"Authorization": "Bearer token-e0002"},
        )
        assert me.status_code == 200
        assert me.json() == {
            "employee_id": "E0002",
            "role": "employee",
            "department": "hr",
        }
        assert service.identity_calls == ["E0002"]


def test_modes_endpoint_exposes_three_fixed_modes() -> None:
    with client_for() as client:
        response = client.get(
            "/api/v1/modes",
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["default"] == "efficient"
    modes = {item["name"]: item for item in payload["modes"]}
    assert set(modes) == {"efficient", "verified", "agentic"}
    assert modes["efficient"]["adaptive"] is True
    assert modes["efficient"]["knowledge_mode"] == "naive"
    assert modes["efficient"]["enable_evidence_termination"] is False
    assert modes["efficient"]["enable_evidence_verifier"] is False
    assert modes["efficient"]["enable_planning_optimization"] is False
    assert modes["efficient"]["enable_context_resolution"] is False
    assert modes["verified"]["adaptive"] is True
    assert modes["verified"]["enable_evidence_termination"] is True
    assert modes["verified"]["enable_evidence_verifier"] is True
    assert modes["verified"]["enable_planning_optimization"] is True
    assert modes["verified"]["enable_context_resolution"] is True
    assert modes["agentic"]["adaptive"] is False


def test_single_chat_response_is_sanitized_and_keeps_trace_metadata() -> None:
    service = FakeService(make_result())
    with client_for(service) as client:
        response = client.post(
            "/api/v1/chat",
            json={"question": "我的2026年年假余额？", "mode": "efficient"},
            headers={
                "Authorization": "Bearer token-e0002",
                "X-Request-ID": "req-custom-1",
            },
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["request_id"] == "req-custom-1"
    assert response.headers["X-Request-ID"] == "req-custom-1"
    assert payload["session_id"] is None
    assert payload["status"] == "success"
    assert payload["answer"] == "测试答案"
    assert payload["citations"][0]["label"] == "C1"
    assert "source_path" not in payload["citations"][0]
    assert payload["tool_trace"] == [
        {"tool_name": "get_leave_balance", "status": "success", "purpose": "获取年假余额"}
    ]
    assert payload["initial_route"] == "single"
    assert payload["final_path"] == "single"
    assert payload["verification_status"] == "passed"
    assert payload["token_usage"] == {"llm_total": 12}
    assert payload["token_usage_available"] == {"llm_total": True}
    assert payload["latencies_ms"] == {"total_ms": 10.5}
    assert payload["tool_call_count"] == 1
    assert payload["retrieval_count"] == 0
    serialized = response.text
    for secret in (
        "TOP_SECRET",
        "tool_result",
        "business_evidence",
        "knowledge_chunks",
        "execution_trace",
        "route_reason",
    ):
        assert secret not in serialized
    assert service.chat_calls == [
        ("我的2026年年假余额？", "efficient", "E0002", "req-custom-1")
    ]


def test_request_validation_rejects_blank_long_invalid_mode_and_identity_fields() -> None:
    with client_for() as client:
        headers = {"Authorization": "Bearer token-e0002"}
        assert client.post("/api/v1/chat", json={"question": "   "}, headers=headers).status_code == 422
        assert (
            client.post(
                "/api/v1/chat",
                json={"question": "x" * 2001},
                headers=headers,
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/chat",
                json={"question": "问题", "mode": "admin"},
                headers=headers,
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/chat",
                json={
                    "question": "问题",
                    "mode": "efficient",
                    "role": "admin",
                    "user_id": "E0001",
                    "department": "it",
                },
                headers=headers,
            ).status_code
            == 422
        )


@pytest.mark.parametrize(
    "status",
    [
        AgentStatus.PERMISSION_DENIED,
        AgentStatus.NOT_FOUND,
        AgentStatus.INSUFFICIENT_EVIDENCE,
        AgentStatus.CLARIFICATION_REQUIRED,
        AgentStatus.ERROR,
    ],
)
def test_business_statuses_are_returned_unchanged(status: AgentStatus) -> None:
    service = FakeService(make_result(status=status, answer="安全业务结果"))
    with client_for(service) as client:
        response = client.post(
            "/api/v1/chat",
            json={"question": "问题"},
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 200
    assert response.json()["status"] == status.value
    assert response.json()["answer"] == "安全业务结果"


def test_authentication_and_infrastructure_errors_are_safe() -> None:
    service = FakeService()
    service.failure = ApiAuthenticationError("SECRET_AUTH")
    with client_for(service) as client:
        response = client.post(
            "/api/v1/chat",
            json={"question": "问题"},
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 401
    assert "SECRET_AUTH" not in response.text

    service = FakeService()
    service.failure = InfrastructureError("SECRET_DB_ERROR")
    with client_for(service) as client:
        response = client.post(
            "/api/v1/chat",
            json={"question": "问题"},
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 503
    assert "SECRET_DB_ERROR" not in response.text
    assert "Traceback" not in response.text

    service = FakeService()
    service.failure = RuntimeError("SECRET_RUNTIME")
    with client_for(service) as client:
        response = client.post(
            "/api/v1/chat",
            json={"question": "问题"},
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 500
    assert "SECRET_RUNTIME" not in response.text
    assert response.headers.get("X-Request-ID")


def test_parse_api_tokens_supports_json_and_csv_and_rejects_bad_config() -> None:
    assert parse_api_tokens('{"tok":"E0002","tok2":"E0018"}') == {
        "tok": "E0002",
        "tok2": "E0018",
    }
    assert parse_api_tokens("tok:E0002, tok2:E0018") == {
        "tok": "E0002",
        "tok2": "E0018",
    }
    with pytest.raises(ValueError):
        parse_api_tokens("bad-format")
    with pytest.raises(ValueError):
        parse_api_tokens('{"tok":"not-employee"}')
    with pytest.raises(TypeError):
        parse_api_tokens('{"tok": 123}')


def test_actual_service_maps_modes_to_fixed_configs() -> None:
    settings = make_settings()
    adaptive_calls: list[dict[str, Any]] = []
    agentic_calls: list[dict[str, Any]] = []

    def fake_adaptive(question, deps, **kwargs):
        adaptive_calls.append(
            {"question": question, "deps": deps, "kwargs": kwargs}
        )
        return make_result()

    def fake_agentic(question, deps, **kwargs):
        agentic_calls.append({"question": question, "deps": deps})
        return make_result()

    class FakeDB:
        def __enter__(self):
            return object()

        def __exit__(self, exc_type, exc, tb):
            return False

    resources = SimpleNamespace(
        settings=settings,
        http_client=SimpleNamespace(close=lambda: None),
        llm_client=object(),
        lazy_rag=SimpleNamespace(settings=settings),
        rag_init_lock=threading.Lock(),
    )

    def identity_loader(db, employee_id):
        return UserContext(
            employee_id=employee_id,
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        )

    service = ApiService(
        resources,  # type: ignore[arg-type]
        db_factory=FakeDB,
        identity_loader=identity_loader,
        run_adaptive_fn=fake_adaptive,
        run_agentic_fn=fake_agentic,
    )
    service.chat("知识问题", "efficient", "E0002", "req-1")
    assert len(adaptive_calls) == 1
    efficient = adaptive_calls[-1]
    assert efficient["kwargs"] == {
        "knowledge_mode": "naive",
        "enable_evidence_termination": False,
        "enable_evidence_verifier": False,
        "enable_planning_optimization": False,
        "enable_context_resolution": False,
    }
    assert agentic_calls == []

    service.chat("增强问题", "verified", "E0002", "req-2")
    verified = adaptive_calls[-1]
    assert verified["kwargs"]["enable_evidence_termination"] is True
    assert verified["kwargs"]["enable_evidence_verifier"] is True
    assert verified["kwargs"]["enable_planning_optimization"] is True
    assert verified["kwargs"]["enable_context_resolution"] is True

    service.chat("原始问题", "agentic", "E0002", "req-3")
    assert len(agentic_calls) == 1
    assert agentic_calls[-1]["deps"].enable_evidence_termination is False
    assert agentic_calls[-1]["deps"].enable_planning_optimization is False
    assert agentic_calls[-1]["deps"].enable_context_resolution is False


def test_build_chat_response_drops_internal_fields() -> None:
    payload = build_chat_response(
        make_result(),
        request_id="req-1",
        session_id="session-1",
    )
    dumped = payload.model_dump(mode="json")
    assert dumped["session_id"] == "session-1"
    assert "tool_result" not in dumped
    assert "business_evidence" not in dumped
    assert "knowledge_chunks" not in dumped
    assert "execution_trace" not in dumped
    assert "route_reason" not in dumped



def test_build_response_falls_back_to_safe_business_trace() -> None:
    result = make_result()
    result = result.model_copy(
        update={
            "tool_call_purposes": [],
            "execution_trace": [
                {
                    "node": "business",
                    "tool_name": "get_leave_balance",
                    "arguments": {"year": 2026},
                    "status": "success",
                }
            ],
        }
    )
    payload = build_chat_response(result, request_id="req-2")
    assert [item.model_dump() for item in payload.tool_trace] == [
        {"tool_name": "get_leave_balance", "status": "success", "purpose": None}
    ]
    assert "2026" not in payload.model_dump_json()


def test_actual_service_maps_identity_and_database_failures() -> None:
    settings = make_settings()
    resources = SimpleNamespace(
        settings=settings,
        http_client=SimpleNamespace(close=lambda: None),
        llm_client=object(),
        lazy_rag=SimpleNamespace(settings=settings),
        rag_init_lock=threading.Lock(),
    )

    class FakeDB:
        def __enter__(self):
            return object()

        def __exit__(self, exc_type, exc, tb):
            return False

    def missing_identity(db, employee_id):
        raise BusinessRecordNotFound(employee_id)

    service = ApiService(
        resources,  # type: ignore[arg-type]
        db_factory=FakeDB,
        identity_loader=missing_identity,
    )
    with pytest.raises(ApiAuthenticationError):
        service.get_identity("E0002")

    class BrokenDB:
        def __enter__(self):
            raise RuntimeError("SECRET_DB")

        def __exit__(self, exc_type, exc, tb):
            return False

    broken = ApiService(
        resources,  # type: ignore[arg-type]
        db_factory=BrokenDB,
        identity_loader=lambda db, employee_id: USER,
    )
    with pytest.raises(InfrastructureError):
        broken.get_identity("E0002")



def test_logs_and_error_responses_do_not_leak_credentials_question_or_secret(
    caplog,
) -> None:
    service = FakeService(make_result())
    with caplog.at_level(logging.INFO), client_for(service) as client:
        response = client.post(
            "/api/v1/chat",
            json={"question": "我的敏感问题文本", "mode": "efficient"},
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 200
    combined = caplog.text + response.text
    assert "token-e0002" not in combined
    assert "我的敏感问题文本" not in combined
    assert "TOP_SECRET" not in combined
    assert "Authorization" not in combined
    # 正常请求日志仍记录 request_id/path/status 用于观测
    assert "api_request" in caplog.text
