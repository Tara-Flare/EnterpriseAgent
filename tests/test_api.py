"""FastAPI 接口、认证、模式映射、脱敏与错误处理测试。"""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace
from typing import Any, Self

import pytest
from fastapi.testclient import TestClient

from enterpriseagent.api.app import create_app
from enterpriseagent.api.dependencies import ApiAuthConfig, parse_api_tokens
from enterpriseagent.api.schemas import (
    ModeName,
    ReadinessComponentStatus,
    ReadinessOverallStatus,
    ReadinessResponse,
)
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
        self.readiness_calls: list[str] = []
        self.readiness_response = ReadinessResponse(
            mysql=ReadinessComponentStatus.READY,
            qdrant=ReadinessComponentStatus.READY,
            llm_configuration=ReadinessComponentStatus.READY,
            overall=ReadinessOverallStatus.READY,
        )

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

    def get_readiness(self, request_id: str = "") -> ReadinessResponse:
        self.readiness_calls.append(request_id)
        if self.failure is not None:
            raise self.failure
        return self.readiness_response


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
    assert modes["efficient"]["enable_context_resolution"] is True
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
        "enable_context_resolution": True,
    }
    assert agentic_calls == []

    from enterpriseagent.events import EventSink

    sse_sink = EventSink("req-sse")
    service.chat(
        "SSE 知识问题",
        "efficient",
        "E0002",
        "req-sse",
        event_sink=sse_sink,
    )
    assert adaptive_calls[-1]["kwargs"] == efficient["kwargs"]
    assert sse_sink.terminal_emitted is True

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


def _diagnostics_result() -> AgentResult:
    base = make_result()
    return base.model_copy(
        update={
            "iterations": 3,
            "router_calls": 1,
            "router_latency_ms": 123.4567,
            "termination_reason": "evidence_sufficient",
            "early_termination_triggered": False,
            "repeated_retrieval_count": 1,
            "no_progress_count": 2,
            "requested_tool_call_count": 4,
            "executed_tool_call_count": 3,
            "skipped_tool_call_count": 1,
            "duplicate_tool_call_count": 0,
            "requested_retrieval_count": 2,
            "verifier_calls": 1,
            "verifier_latency_ms": 45.6789,
            "contradiction_count": 0,
            "unsupported_claim_count": 1,
            "repair_attempted": True,
            "repair_success": False,
            "route_reason": "sk-SECRET_ROUTE E0094 年假余额 4天",
            "route_error": "SECRET_ROUTE_ERROR",
            "verification_error": "SECRET_VERIFY_ERROR",
            "tool_call_purposes": [
                {
                    "tool_name": "get_leave_balance",
                    "purpose": "SECRET_TOOL_PURPOSE E0094 年假",
                    "status": "success",
                    "result": "SECRET_TOOL_RESULT",
                }
            ],
            "evidence_stats": {
                "retrieved_knowledge_chunks": 5,
                "context_knowledge_chunks": 3,
                "dropped_knowledge_chunks": 2,
                "retrieved_business_evidence": 2,
                "context_business_evidence": 1,
                "dropped_business_evidence": 1,
                "cited_knowledge_chunks": 2,
                "cited_business_sources": 1,
            },
            "evidence_gain": {
                "knowledge_retrievals": [
                    {
                        "requested_query": "SECRET_QUERY",
                        "new_chunks": [{"content": "SECRET_CHUNK_BODY"}],
                    }
                ],
                "totals": {
                    "knowledge_retrieval_attempts": 2,
                    "new_chunks": 1,
                    "duplicate_chunks": 1,
                    "suppressed_retrieval_count": 1,
                    "business_new_facts": 2,
                    "business_duplicate_facts": 1,
                    "business_failed_queries": 0,
                },
            },
        }
    )


def test_agent_diagnostics_mapping_and_sensitive_fields_excluded() -> None:
    result = _diagnostics_result()
    payload = build_chat_response(result, request_id="req-diag", session_id="s-1")
    dumped = payload.model_dump(mode="json")
    diag = dumped["agent_diagnostics"]
    assert diag == {
        "iterations": 3,
        "router_calls": 1,
        "router_latency_ms": 123.457,
        "termination_reason": "evidence_sufficient",
        "early_termination_triggered": False,
        "repeated_retrieval_count": 1,
        "no_progress_count": 2,
        "requested_tool_call_count": 4,
        "executed_tool_call_count": 3,
        "skipped_tool_call_count": 1,
        "duplicate_tool_call_count": 0,
        "requested_retrieval_count": 2,
        "verifier_calls": 1,
        "verifier_latency_ms": 45.679,
        "contradiction_count": 0,
        "unsupported_claim_count": 1,
        "repair_attempted": True,
        "repair_success": False,
        "evidence_stats": {
            "retrieved_knowledge_chunks": 5,
            "context_knowledge_chunks": 3,
            "dropped_knowledge_chunks": 2,
            "retrieved_business_evidence": 2,
            "context_business_evidence": 1,
            "dropped_business_evidence": 1,
            "cited_knowledge_chunks": 2,
            "cited_business_sources": 1,
        },
        "evidence_gain": {
            "knowledge_retrieval_attempts": 2,
            "new_chunks": 1,
            "duplicate_chunks": 1,
            "suppressed_retrieval_count": 1,
            "business_new_facts": 2,
            "business_duplicate_facts": 1,
            "business_failed_queries": 0,
        },
    }
    # 工具目的不安全自由文本被本地安全映射替换，原始敏感字段不返回
    assert dumped["tool_trace"] == [
        {
            "tool_name": "get_leave_balance",
            "status": "success",
            "purpose": "获取指定年份年假余额",
        }
    ]
    serialized = payload.model_dump_json()
    for secret in (
        "SECRET_ROUTE",
        "SECRET_ROUTE_ERROR",
        "SECRET_VERIFY_ERROR",
        "SECRET_TOOL_PURPOSE",
        "SECRET_TOOL_RESULT",
        "SECRET_QUERY",
        "SECRET_CHUNK_BODY",
        "E0094",
        "TOP_SECRET",
        "route_reason",
        "route_error",
        "verification_error",
        "knowledge_retrievals",
        "execution_trace",
    ):
        assert secret not in serialized


def test_agent_diagnostics_invalid_and_missing_values_are_sanitized() -> None:
    result = make_result().model_copy(
        update={
            "iterations": -1,
            "router_calls": True,
            "router_latency_ms": float("nan"),
            "termination_reason": "SECRET_TERMINATION",
            "early_termination_triggered": "yes",
            "requested_tool_call_count": -2,
            "verification_status": None,
            "verifier_calls": 3,
            "verifier_latency_ms": float("inf"),
            "repair_attempted": True,
            "evidence_stats": {
                "retrieved_knowledge_chunks": -1,
                "context_knowledge_chunks": True,
                "dropped_knowledge_chunks": "2",
            },
            "evidence_gain": {
                "totals": {
                    "new_chunks": -1,
                    "duplicate_chunks": True,
                    "business_failed_queries": "0",
                }
            },
        }
    )
    payload = build_chat_response(result, request_id="req-invalid")
    diag = payload.agent_diagnostics
    assert diag is not None
    assert diag.iterations is None
    assert diag.router_calls is None
    assert diag.router_latency_ms is None
    assert diag.termination_reason is None
    assert diag.early_termination_triggered is None
    assert diag.requested_tool_call_count is None
    # 未启用 Verifier 时不得把默认 0/False 伪装为可用指标
    assert diag.verifier_calls is None
    assert diag.verifier_latency_ms is None
    assert diag.repair_attempted is None
    assert diag.evidence_stats is None
    assert diag.evidence_gain is None
    assert payload.model_dump(mode="json")["agent_diagnostics"]["iterations"] is None


def test_single_and_session_endpoints_return_same_diagnostics_shape() -> None:
    service = FakeService(_diagnostics_result())
    with client_for(service) as client:
        headers = {"Authorization": "Bearer token-e0002"}
        single = client.post(
            "/api/v1/chat",
            json={"question": "问题", "mode": "efficient"},
            headers=headers,
        )
        assert single.status_code == 200
        single_diag = single.json()["agent_diagnostics"]
        assert single_diag["iterations"] == 3
        assert single_diag["verifier_calls"] == 1
        assert single_diag["evidence_stats"]["retrieved_knowledge_chunks"] == 5
        assert single_diag["evidence_gain"]["new_chunks"] == 1
        assert "SECRET_" not in single.text

        created = client.post(
            "/api/v1/sessions",
            json={"mode": "efficient"},
            headers=headers,
        )
        assert created.status_code == 201
        session_id = created.json()["session_id"]
        session_response = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={"question": "多轮问题"},
            headers=headers,
        )
        assert session_response.status_code == 200
        session_diag = session_response.json()["agent_diagnostics"]
        assert session_diag == single_diag
        assert "SECRET_" not in session_response.text


@pytest.mark.parametrize(
    ("status", "verification_status"),
    [
        (AgentStatus.SUCCESS, None),
        (AgentStatus.PERMISSION_DENIED, "skipped"),
        (AgentStatus.INSUFFICIENT_EVIDENCE, "skipped"),
        (AgentStatus.ERROR, "error"),
    ],
)
def test_agent_diagnostics_handles_different_agent_paths(
    status: AgentStatus, verification_status: str | None
) -> None:
    result = make_result(status=status).model_copy(
        update={
            "verification_status": verification_status,
            "initial_route": "knowledge" if status == AgentStatus.SUCCESS else "single",
            "final_path": "knowledge" if status == AgentStatus.SUCCESS else "single",
            "tool_call_count": 0,
            "retrieval_count": 1 if status == AgentStatus.SUCCESS else 0,
            "evidence_stats": {},
            "evidence_gain": {},
            "verification_error": "SECRET_VERIFICATION_ERROR",
        }
    )
    payload = build_chat_response(result, request_id="req-path")
    assert payload.status == status.value
    assert payload.verification_status == verification_status
    assert payload.agent_diagnostics is not None
    if verification_status is None:
        assert payload.agent_diagnostics.verifier_calls is None
        assert payload.agent_diagnostics.verifier_latency_ms is None
    assert "SECRET_VERIFICATION_ERROR" not in payload.model_dump_json()


class FakeReadinessMySQL:
    def __init__(
        self,
        *,
        row: dict[str, Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.row = {"ok": 1} if row is None and error is None else row
        self.error = error
        self.queries: list[str] = []
        self.closed = False

    def __enter__(self) -> Self:
        if self.error is not None:
            raise self.error
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def fetch_one(
        self,
        query: str,
        params: Any = None,
    ) -> dict[str, Any] | None:
        _ = params
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return self.row

    def close(self) -> None:
        self.closed = True


class FakeReadinessQdrant:
    def __init__(
        self,
        *,
        names: list[str] | None = None,
        list_error: Exception | None = None,
        get_error: Exception | None = None,
    ) -> None:
        from enterpriseagent.rag.retrieval.qdrant_index import COLLECTION_NAMES

        self.names = (
            list(COLLECTION_NAMES.values()) if names is None else list(names)
        )
        self.list_error = list_error
        self.get_error = get_error
        self.calls: list[tuple[str, Any]] = []
        self.closed = False

    def get_collections(self) -> Any:
        self.calls.append(("get_collections", None))
        if self.list_error is not None:
            raise self.list_error
        return SimpleNamespace(
            collections=[SimpleNamespace(name=name) for name in self.names]
        )

    def get_collection(self, name: str) -> Any:
        self.calls.append(("get_collection", name))
        if self.get_error is not None:
            raise self.get_error
        if name not in self.names:
            raise RuntimeError("collection missing")
        return SimpleNamespace(name=name)

    def close(self) -> None:
        self.closed = True


class ExplodingLLM:
    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"LLM must not be called during readiness: {name}")


class ReadinessFakeDB:
    def __enter__(self) -> object:
        return object()

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def make_readiness_service(
    *,
    settings: Settings | None = None,
    mysql_factory: Any = None,
    qdrant_factory: Any = None,
    db_factory: Any = None,
    run_adaptive_fn: Any = None,
) -> ApiService:
    active_settings = settings or make_settings()
    resources = SimpleNamespace(
        settings=active_settings,
        http_client=SimpleNamespace(close=lambda: None),
        llm_client=ExplodingLLM(),
        lazy_rag=SimpleNamespace(settings=active_settings),
        rag_init_lock=threading.Lock(),
    )
    return ApiService(
        resources,  # type: ignore[arg-type]
        db_factory=db_factory,
        identity_loader=lambda db, employee_id: USER,
        run_adaptive_fn=run_adaptive_fn or (lambda *a, **k: make_result()),
        run_agentic_fn=lambda *a, **k: make_result(),
        readiness_mysql_factory=mysql_factory
        or (lambda: FakeReadinessMySQL()),
        readiness_qdrant_client_factory=qdrant_factory
        or (lambda: FakeReadinessQdrant()),
    )


def test_health_liveness_and_readiness_are_distinct_and_protected() -> None:
    service = FakeService()
    service.readiness_response = ReadinessResponse(
        mysql=ReadinessComponentStatus.UNAVAILABLE,
        qdrant=ReadinessComponentStatus.UNAVAILABLE,
        llm_configuration=ReadinessComponentStatus.UNAVAILABLE,
        overall=ReadinessOverallStatus.UNAVAILABLE,
    )
    with client_for(service) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "service": "enterpriseagent-api",
        }
        assert service.readiness_calls == []

        assert client.get("/api/v1/readiness").status_code == 401
        assert (
            client.get(
                "/api/v1/readiness",
                headers={"Authorization": "Bearer invalid"},
            ).status_code
            == 401
        )
        assert service.readiness_calls == []

        response = client.get(
            "/api/v1/readiness",
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 200
    assert response.json() == {
        "api": "ready",
        "mysql": "unavailable",
        "qdrant": "unavailable",
        "llm_configuration": "unavailable",
        "overall": "unavailable",
    }
    assert len(service.readiness_calls) == 1


@pytest.mark.parametrize(
    ("row", "error", "expected"),
    [
        ({"ok": 1}, None, "ready"),
        (None, TimeoutError("SECRET_MYSQL_TIMEOUT"), "unavailable"),
        (
            None,
            RuntimeError("SECRET_MYSQL_PASSWORD host=10.0.0.5 SQL=SELECT 1"),
            "unavailable",
        ),
        ({"ok": 0}, None, "unavailable"),
    ],
    ids=["success", "timeout", "connection_failure", "invalid_result"],
)
def test_readiness_mysql_success_timeout_and_connection_failure(
    row: dict[str, Any] | None,
    error: Exception | None,
    expected: str,
) -> None:
    created: list[FakeReadinessMySQL] = []

    def factory() -> FakeReadinessMySQL:
        client = FakeReadinessMySQL(row=row, error=error)
        created.append(client)
        return client

    service = make_readiness_service(mysql_factory=factory)
    response = service.get_readiness("req-mysql")
    assert response.mysql.value == expected
    assert created and created[0].closed is True
    if error is None:
        assert created[0].queries == ["SELECT 1 AS ok"]
    assert response.qdrant.value == "ready"
    assert response.llm_configuration.value == "ready"
    assert response.overall.value == (
        "ready" if expected == "ready" else "degraded"
    )


def test_readiness_qdrant_existing_missing_and_connection_failure() -> None:
    from enterpriseagent.rag.retrieval.qdrant_index import COLLECTION_NAMES
    from enterpriseagent.schemas.chunk import ChunkStrategy

    ready_clients: list[FakeReadinessQdrant] = []
    markdown_collection = COLLECTION_NAMES[ChunkStrategy.MARKDOWN_STRUCTURE]

    def ready_factory() -> FakeReadinessQdrant:
        client = FakeReadinessQdrant(names=[markdown_collection])
        ready_clients.append(client)
        return client

    ready = make_readiness_service(qdrant_factory=ready_factory).get_readiness(
        "req-qdrant"
    )
    assert ready.qdrant.value == "ready"
    assert ready.overall.value == "ready"
    assert ready_clients[0].closed is True
    assert ready_clients[0].calls == [
        ("get_collections", None),
        ("get_collection", markdown_collection),
    ]

    missing_client = FakeReadinessQdrant(names=[])
    missing = make_readiness_service(
        qdrant_factory=lambda: missing_client
    ).get_readiness("req-qdrant-missing")
    assert missing.qdrant.value == "unavailable"
    assert missing.mysql.value == "ready"
    assert missing.llm_configuration.value == "ready"
    assert missing.overall.value == "degraded"
    assert [name for name, _ in missing_client.calls] == ["get_collections"]
    assert missing_client.closed is True

    broken_client = FakeReadinessQdrant(
        list_error=RuntimeError("SECRET_QDRANT_URL http://10.0.0.9:6333")
    )
    broken = make_readiness_service(
        qdrant_factory=lambda: broken_client
    ).get_readiness("req-qdrant-broken")
    assert broken.qdrant.value == "unavailable"
    assert broken.mysql.value == "ready"
    assert broken.overall.value == "degraded"
    assert broken_client.closed is True


def test_readiness_qdrant_checks_collections_by_enabled_knowledge_source() -> None:
    from enterpriseagent.rag.retrieval.qdrant_index import (
        COLLECTION_NAMES,
        DOCLING_COLLECTION_NAME,
    )
    from enterpriseagent.schemas.chunk import ChunkStrategy

    markdown_collection = COLLECTION_NAMES[ChunkStrategy.MARKDOWN_STRUCTURE]
    docling_settings = make_settings().model_copy(
        update={
            "knowledge_source": "docling",
            "docling_collection_name": "enterprise_chunks_docling_custom_v1",
        }
    )
    docling_client = FakeReadinessQdrant(
        names=["enterprise_chunks_docling_custom_v1"]
    )
    docling = make_readiness_service(
        settings=docling_settings,
        qdrant_factory=lambda: docling_client,
    ).get_readiness("req-docling")
    assert docling.qdrant.value == "ready"
    assert docling_client.calls == [
        ("get_collections", None),
        ("get_collection", "enterprise_chunks_docling_custom_v1"),
    ]

    union_settings = make_settings().model_copy(
        update={"knowledge_source": "markdown+docling"}
    )
    union_client = FakeReadinessQdrant(
        names=[markdown_collection, DOCLING_COLLECTION_NAME]
    )
    union = make_readiness_service(
        settings=union_settings,
        qdrant_factory=lambda: union_client,
    ).get_readiness("req-union")
    assert union.qdrant.value == "ready"
    assert union_client.calls == [
        ("get_collections", None),
        ("get_collection", DOCLING_COLLECTION_NAME),
        ("get_collection", markdown_collection),
    ]

    missing_docling_client = FakeReadinessQdrant(names=[markdown_collection])
    missing_docling = make_readiness_service(
        settings=make_settings().model_copy(
            update={"knowledge_source": "markdown+docling"}
        ),
        qdrant_factory=lambda: missing_docling_client,
    ).get_readiness("req-union-missing")
    assert missing_docling.qdrant.value == "unavailable"
    assert [name for name, _ in missing_docling_client.calls] == ["get_collections"]


@pytest.mark.parametrize(
    "update",
    [
        {"llm_api_key": None},
        {"llm_model": "   "},
        {"llm_base_url": "ftp://invalid"},
    ],
    ids=["missing_key", "missing_model", "invalid_base_url"],
)
def test_readiness_llm_configuration_missing_does_not_call_model(
    update: dict[str, Any],
) -> None:
    from pydantic import SecretStr

    if update.get("llm_api_key") is None and "llm_api_key" in update:
        update = {**update, "llm_api_key": SecretStr("")}
    settings = make_settings().model_copy(update=update)
    service = make_readiness_service(settings=settings)
    response = service.get_readiness("req-llm")
    assert response.llm_configuration.value == "unavailable"
    assert response.mysql.value == "ready"
    assert response.qdrant.value == "ready"
    assert response.overall.value == "degraded"


def test_readiness_isolates_single_dependency_failures_and_overall_status() -> None:
    def run(
        *,
        mysql_ok: bool,
        qdrant_ok: bool,
        llm_ok: bool,
    ) -> ReadinessResponse:
        settings = make_settings()
        if not llm_ok:
            from pydantic import SecretStr

            settings = settings.model_copy(
                update={"llm_api_key": SecretStr("")}
            )
        mysql_calls = 0
        qdrant_calls = 0

        def mysql_factory() -> FakeReadinessMySQL:
            nonlocal mysql_calls
            mysql_calls += 1
            return FakeReadinessMySQL(
                error=None if mysql_ok else TimeoutError("mysql down")
            )

        def qdrant_factory() -> FakeReadinessQdrant:
            nonlocal qdrant_calls
            qdrant_calls += 1
            return FakeReadinessQdrant(
                list_error=None if qdrant_ok else RuntimeError("qdrant down")
            )

        service = make_readiness_service(
            settings=settings,
            mysql_factory=mysql_factory,
            qdrant_factory=qdrant_factory,
        )
        response = service.get_readiness("req-isolation")
        assert mysql_calls == 1
        assert qdrant_calls == 1
        return response

    all_ready = run(mysql_ok=True, qdrant_ok=True, llm_ok=True)
    assert all_ready.model_dump(mode="json") == {
        "api": "ready",
        "mysql": "ready",
        "qdrant": "ready",
        "llm_configuration": "ready",
        "overall": "ready",
    }
    mysql_down = run(mysql_ok=False, qdrant_ok=True, llm_ok=True)
    assert mysql_down.mysql.value == "unavailable"
    assert mysql_down.qdrant.value == "ready"
    assert mysql_down.llm_configuration.value == "ready"
    assert mysql_down.overall.value == "degraded"
    qdrant_down = run(mysql_ok=True, qdrant_ok=False, llm_ok=True)
    assert qdrant_down.mysql.value == "ready"
    assert qdrant_down.qdrant.value == "unavailable"
    assert qdrant_down.llm_configuration.value == "ready"
    assert qdrant_down.overall.value == "degraded"
    llm_down = run(mysql_ok=True, qdrant_ok=True, llm_ok=False)
    assert llm_down.mysql.value == "ready"
    assert llm_down.qdrant.value == "ready"
    assert llm_down.llm_configuration.value == "unavailable"
    assert llm_down.overall.value == "degraded"
    all_down = run(mysql_ok=False, qdrant_ok=False, llm_ok=False)
    assert all_down.overall.value == "unavailable"


def test_readiness_sensitive_info_never_enters_response_or_logs(caplog) -> None:
    from pydantic import SecretStr

    secret_key = "sk-SECRET_READINESS_KEY_123456"
    secret_password = "SECRET_MYSQL_PASSWORD_987654"
    settings = make_settings().model_copy(
        update={"llm_api_key": SecretStr(secret_key)}
    )
    service = make_readiness_service(
        settings=settings,
        mysql_factory=lambda: FakeReadinessMySQL(
            error=RuntimeError(
                f"MySQL connection failed password={secret_password} "
                "host=10.0.0.7 SQL=SELECT 1"
            )
        ),
        qdrant_factory=lambda: FakeReadinessQdrant(
            list_error=RuntimeError(
                "http://10.0.0.8:6333 token=SECRET_QDRANT_TOKEN"
            )
        ),
    )
    with (
        caplog.at_level(logging.INFO),
        TestClient(create_app(service=service, auth_config=AUTH)) as client,
    ):
        response = client.get(
            "/api/v1/readiness",
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload == {
        "api": "ready",
        "mysql": "unavailable",
        "qdrant": "unavailable",
        "llm_configuration": "ready",
        "overall": "degraded",
    }
    combined = response.text + caplog.text
    for sensitive in (
        secret_key,
        secret_password,
        "SECRET_QDRANT_TOKEN",
        "10.0.0.7",
        "10.0.0.8",
        "SELECT 1",
        "password=",
        "token=",
        "token-e0002",
        "Traceback",
    ):
        assert sensitive not in combined
    assert "api_readiness_checked" in caplog.text


def test_chat_requests_do_not_trigger_readiness_probes() -> None:
    mysql_calls = 0
    qdrant_calls = 0

    def mysql_factory() -> FakeReadinessMySQL:
        nonlocal mysql_calls
        mysql_calls += 1
        return FakeReadinessMySQL()

    def qdrant_factory() -> FakeReadinessQdrant:
        nonlocal qdrant_calls
        qdrant_calls += 1
        return FakeReadinessQdrant()

    service = make_readiness_service(
        mysql_factory=mysql_factory,
        qdrant_factory=qdrant_factory,
        db_factory=ReadinessFakeDB,
        run_adaptive_fn=lambda *a, **k: make_result(),
    )
    service.chat("普通聊天", "efficient", "E0002", "req-chat")
    assert mysql_calls == 0
    assert qdrant_calls == 0
    service.get_readiness("req-explicit")
    assert mysql_calls == 1
    assert qdrant_calls == 1
