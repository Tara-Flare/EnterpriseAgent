"""P4.3 Execution Persistence、Recovery 与 HITL 回归测试。"""

from __future__ import annotations

import threading
import time
from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("langgraph")

from enterpriseagent.agent.checkpoint import (
    CheckpointerResource,
    create_memory_checkpointer,
)
from enterpriseagent.agent.execution_repository import (
    ExecutionRecord,
    ExecutionRepositoryConfigurationError,
    ExecutionRepositoryError,
    ExecutionRepositoryResource,
    ExecutionStatus,
    InMemoryExecutionRepository,
    initialize_execution_repository,
    open_execution_repository,
)
from enterpriseagent.agent.session_repository import (
    InMemorySessionRepository,
    SessionRepositoryResource,
)
from enterpriseagent.api.app import create_app
from enterpriseagent.api.dependencies import ApiAuthConfig
from enterpriseagent.api.service import (
    ApiService,
    ExecutionAccessDeniedError,
    ExecutionNotFoundError,
    ExecutionStateError,
)
from enterpriseagent.config import Settings
from enterpriseagent.rag.schemas import GroundedAnswer, RetrievalResult
from enterpriseagent.schemas.agent import (
    AgentIntent,
    AgentResult,
    AgentStatus,
    FallbackDecision,
    ToolName,
)
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.document import DocumentStatus
from enterpriseagent.schemas.llm import TokenUsage, ToolCall, ToolCallResponse
from enterpriseagent.tools.business import UserContext

USER = UserContext(
    employee_id="E0002",
    role=Role.EMPLOYEE,
    department=DepartmentId.HR,
)


def make_settings(**overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "llm_api_key": "sk-test",
        "llm_base_url": "https://api.example.com/v1",
        "llm_model": "test-model",
        "embedding_dimension": 4,
        "final_top_k": 5,
        "rag_max_context_chars": 6000,
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)  # type: ignore[call-arg]


class FakeIdentityDB:
    def __init__(self, rows: dict[str, dict[str, Any]] | None = None) -> None:
        self.rows = rows or {
            "E0002": {
                "employee_id": "E0002",
                "role": "employee",
                "department": "hr",
            },
            "E0011": {
                "employee_id": "E0011",
                "role": "manager",
                "department": "finance",
            },
        }

    def fetch_one(self, query: str, params: tuple[Any, ...]):
        _ = query
        employee_id = str(params[0]) if params else ""
        row = self.rows.get(employee_id)
        if row is None:
            return None
        return {"status": "active", **row}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeExecutionLLM:
    def __init__(
        self,
        native_calls: list[list[ToolCall]] | None = None,
        *,
        answer: GroundedAnswer | None = None,
    ) -> None:
        self.native_calls = list(native_calls or [])
        self.answer = answer or GroundedAnswer(
            answer="员工实际职级为 P1 [B1]。",
            answerable=True,
            citations=["B1"],
        )
        self.native_count = 0
        self.structured_count = 0

    def chat_with_tools(self, messages, tools, **kwargs) -> ToolCallResponse:
        _ = messages, tools, kwargs
        self.native_count += 1
        calls = self.native_calls.pop(0) if self.native_calls else []
        return ToolCallResponse(
            content="",
            tool_calls=calls,
            model="fake-model",
            usage=TokenUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
            latency_ms=1.0,
            finish_reason="tool_calls" if calls else "stop",
        )

    def structured_chat(self, messages, response_model, **kwargs):
        _ = messages, kwargs
        if response_model is FallbackDecision:
            return SimpleNamespace(
                data=FallbackDecision(intent="direct", message="直接回答"),
                usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )
        self.structured_count += 1
        return SimpleNamespace(
            data=self.answer,
            usage=TokenUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
        )


class FakeExecutionRAG:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def retrieve(self, query, role, **kwargs) -> RetrievalResult:
        _ = kwargs
        chunk = Chunk(
            chunk_id="chk_0000000000000999",
            document_id="FIN-001",
            title="差旅费用管理制度",
            content="住宿标准为 500 元/晚。",
            section="二、住宿标准",
            section_index=1,
            version="2.0",
            effective_date=date(2026, 1, 1),
            status=DocumentStatus.ACTIVE,
            allowed_roles=[Role.EMPLOYEE, Role.MANAGER, Role.ADMIN],
            related_documents=[],
            source_path="data/documents/finance/FIN-001_v2.0.md",
            char_start=0,
            char_end=13,
            line_start=1,
            line_end=2,
            chunk_index=0,
            strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
            chunk_size=512,
            chunk_overlap=64,
            is_oversized=False,
        )
        return RetrievalResult(
            status="success",
            query=query,
            role=Role(role),
            strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
            chunks=[chunk],
            scores={chunk.chunk_id: 0.9},
            token_usage={"query_embedding": 2},
            token_usage_available={"query_embedding": True},
            latencies_ms={"retrieval_ms": 1.0},
        )


def profile_call(call_id: str = "c1") -> ToolCall:
    return ToolCall(
        id=call_id,
        name=ToolName.GET_EMPLOYEE_PROFILE.value,
        arguments={},
    )


def make_service(
    *,
    checkpointer_resource: CheckpointerResource,
    execution_repository: InMemoryExecutionRepository,
    session_repository: InMemorySessionRepository,
    llm: FakeExecutionLLM,
    node_hook=None,
    db: FakeIdentityDB | None = None,
) -> ApiService:
    settings = make_settings()
    resources = SimpleNamespace(
        settings=settings,
        http_client=SimpleNamespace(close=lambda: None),
        llm_client=llm,
        lazy_rag=FakeExecutionRAG(settings),
        rag_init_lock=threading.Lock(),
        checkpointer=checkpointer_resource,
        execution_repository=ExecutionRepositoryResource(
            backend="memory",
            repository=execution_repository,
        ),
        session_repository=SessionRepositoryResource(
            backend="memory",
            repository=session_repository,
        ),
    )
    return ApiService(
        resources,  # type: ignore[arg-type]
        db_factory=lambda: db or FakeIdentityDB(),
        execution_node_hook=node_hook,
    )


def patch_business_tool(monkeypatch, executed: list[str]) -> None:
    def fake_execute(deps, tool_name, args):
        _ = deps, args
        executed.append(tool_name.value)
        return {
            "employee_id": "E0002",
            "full_name": "测试员工",
            "job_level": "P1",
            "department": "hr",
            "role": "employee",
        }

    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        fake_execute,
    )


def test_execution_repository_crud_and_config() -> None:
    repository = InMemoryExecutionRepository()
    now = time.time()
    record = ExecutionRecord(
        execution_id="exec-1",
        session_id="sid-1",
        owner_employee_id="E0002",
        thread_id="exec-1",
        execution_status=ExecutionStatus.RUNNING,
        created_at=now,
        updated_at=now,
    )
    repository.create(record)
    assert repository.get("exec-1") == record
    updated = record.model_copy(
        update={
            "execution_status": ExecutionStatus.COMPLETED,
            "agent_status": AgentStatus.SUCCESS.value,
            "updated_at": now + 1,
        }
    )
    repository.update(updated)
    assert repository.get("exec-1").execution_status is ExecutionStatus.COMPLETED
    with pytest.raises(ExecutionRepositoryError):
        repository.create(record.model_copy(update={"execution_id": "exec-2"}))
    repository.delete("exec-1")
    assert repository.get("exec-1") is None

    none_resource = open_execution_repository(make_settings())
    assert none_resource.backend == "none"
    assert none_resource.repository is None
    none_resource.close()

    memory_resource = open_execution_repository(
        make_settings(agent_checkpoint_backend="memory")
    )
    assert memory_resource.backend == "memory"
    assert isinstance(memory_resource.repository, InMemoryExecutionRepository)
    memory_resource.close()
    with pytest.raises(ExecutionRepositoryConfigurationError):
        initialize_execution_repository(
            ExecutionRepositoryResource(
                backend="none",
                repository=None,
            )
        )


def test_normal_execution_persists_independent_ids_and_commits_session_once(
    monkeypatch,
) -> None:
    executed: list[str] = []
    patch_business_tool(monkeypatch, executed)
    checkpointer = CheckpointerResource(
        backend="memory",
        saver=create_memory_checkpointer(),
    )
    execution_repo = InMemoryExecutionRepository()
    session_repo = InMemorySessionRepository()
    llm = FakeExecutionLLM([[profile_call()], []])
    service = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=llm,
    )
    session_record = service.create_session("agentic", "E0002", "req-create")
    outcome = service.start_execution(
        "查询我的实际职级",
        "E0002",
        "req-exec",
        session_id=session_record.session_id,
    )
    assert outcome.record.execution_status is ExecutionStatus.COMPLETED
    assert outcome.record.agent_status == AgentStatus.SUCCESS.value
    assert outcome.record.execution_id != session_record.session_id
    assert outcome.record.thread_id == outcome.record.execution_id
    assert outcome.record.session_committed is True
    assert outcome.result is not None
    assert outcome.result.status == AgentStatus.SUCCESS
    assert outcome.result.iterations == 2
    assert outcome.result.executed_tool_call_count == 1
    assert outcome.result.token_usage["agent_decide_total"] == 10
    assert outcome.result.token_usage["agent_answer_total"] == 7
    assert executed == ["get_employee_profile"]

    session = service.session_manager.get_owned(
        session_record.session_id,
        "E0002",
    )
    assert [message.content for message in session.chat_session.history] == [
        "查询我的实际职级",
        "员工实际职级为 P1 [B1]。",
    ]
    assert outcome.record.execution_id in session.chat_session.committed_execution_ids
    assert service.get_execution(
        outcome.record.execution_id,
        "E0002",
    ).result.answer == outcome.result.answer
    with pytest.raises(ExecutionAccessDeniedError):
        service.get_execution(outcome.record.execution_id, "E0011")
    with pytest.raises(ExecutionNotFoundError):
        service.get_execution("exec_missing", "E0002")


def test_execution_recovers_after_node_boundary_failure_without_duplicate_commit(
    monkeypatch,
) -> None:
    executed: list[str] = []
    patch_business_tool(monkeypatch, executed)
    checkpointer = CheckpointerResource(
        backend="memory",
        saver=create_memory_checkpointer(),
    )
    execution_repo = InMemoryExecutionRepository()
    session_repo = InMemorySessionRepository()
    fail_once = {"count": 0}

    def hook(node_name: str, state: Any) -> None:
        _ = state
        if node_name == "respond" and fail_once["count"] == 0:
            fail_once["count"] += 1
            raise RuntimeError("simulated node failure")

    llm_first = FakeExecutionLLM([[profile_call()], []])
    service_first = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=llm_first,
        node_hook=hook,
    )
    session_record = service_first.create_session("agentic", "E0002", "req-create")
    failed = service_first.start_execution(
        "查询我的实际职级",
        "E0002",
        "req-exec",
        session_id=session_record.session_id,
    )
    assert failed.record.execution_status is ExecutionStatus.FAILED
    assert failed.result is None
    assert failed.record.error_summary == "node_error:RuntimeError"
    assert llm_first.native_count == 2
    assert llm_first.structured_count == 0
    assert executed == ["get_employee_profile"]
    session_after_fail = service_first.session_manager.get_owned(
        session_record.session_id,
        "E0002",
    )
    assert session_after_fail.chat_session.history == []

    # 模拟重启：新的 ApiService/FakeLLM，但共享 Checkpointer 与持久化仓库
    llm_second = FakeExecutionLLM([[]])
    service_second = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=llm_second,
    )
    resumed = service_second.resume_execution(
        failed.record.execution_id,
        "E0002",
        "req-resume",
    )
    assert resumed.record.execution_status is ExecutionStatus.COMPLETED
    assert resumed.record.agent_status == AgentStatus.SUCCESS.value
    assert resumed.record.session_committed is True
    assert resumed.result is not None
    assert resumed.result.answer == "员工实际职级为 P1 [B1]。"
    # decide/execute_tools 未重新执行，仅 respond 重新执行
    assert llm_second.native_count == 0
    assert llm_second.structured_count == 1
    assert executed == ["get_employee_profile"]
    assert resumed.result.iterations == 2
    assert resumed.result.executed_tool_call_count == 1
    assert resumed.result.token_usage["agent_decide_total"] == 10
    assert resumed.result.token_usage["agent_answer_total"] == 7

    session = service_second.session_manager.get_owned(
        session_record.session_id,
        "E0002",
    )
    assert [message.content for message in session.chat_session.history] == [
        "查询我的实际职级",
        "员工实际职级为 P1 [B1]。",
    ]
    # 重复恢复已完成任务：不重新执行、不重复追加 Session
    again = service_second.resume_execution(
        failed.record.execution_id,
        "E0002",
        "req-resume-again",
    )
    assert again.record.execution_status is ExecutionStatus.COMPLETED
    assert llm_second.structured_count == 1
    session_again = service_second.session_manager.get_owned(
        session_record.session_id,
        "E0002",
    )
    assert len(session_again.chat_session.history) == 2
    assert session_again.chat_session.token_usage["agent_answer_total"] == 7


def test_interrupt_confirm_approve_and_reject_with_restart(monkeypatch) -> None:
    executed: list[str] = []
    patch_business_tool(monkeypatch, executed)
    checkpointer = CheckpointerResource(
        backend="memory",
        saver=create_memory_checkpointer(),
    )
    execution_repo = InMemoryExecutionRepository()
    session_repo = InMemorySessionRepository()
    llm_first = FakeExecutionLLM([[profile_call()], []])
    service_first = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=llm_first,
    )
    session_record = service_first.create_session("agentic", "E0002", "req-create")
    waiting = service_first.start_execution(
        "查询我的实际职级",
        "E0002",
        "req-confirm",
        session_id=session_record.session_id,
        require_confirmation=True,
    )
    assert waiting.record.execution_status is ExecutionStatus.WAITING_CONFIRMATION
    assert waiting.record.confirmation_prompt
    assert "确认" in waiting.record.confirmation_prompt
    assert executed == []
    assert service_first.session_manager.get_owned(
        session_record.session_id,
        "E0002",
    ).chat_session.history == []

    llm_second = FakeExecutionLLM([[]])
    service_second = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=llm_second,
    )
    with pytest.raises(ExecutionAccessDeniedError):
        service_second.confirm_execution(
            waiting.record.execution_id,
            True,
            "E0011",
            "req-forbidden",
        )
    with pytest.raises(ExecutionStateError):
        service_second.resume_execution(
            waiting.record.execution_id,
            "E0002",
            "req-resume-confirm",
        )
    approved = service_second.confirm_execution(
        waiting.record.execution_id,
        True,
        "E0002",
        "req-approve",
    )
    assert approved.record.execution_status is ExecutionStatus.COMPLETED
    assert approved.result is not None
    assert approved.result.status == AgentStatus.SUCCESS
    assert executed == ["get_employee_profile"]
    assert llm_second.native_count == 1
    assert llm_second.structured_count == 1
    session = service_second.session_manager.get_owned(
        session_record.session_id,
        "E0002",
    )
    assert len(session.chat_session.history) == 2

    # 拒绝确认：不执行业务工具，返回 cancelled，并只提交一次 Session
    executed.clear()
    session_reject = service_second.create_session(
        "agentic",
        "E0002",
        "req-create-reject",
    )
    llm_reject = FakeExecutionLLM([[profile_call("c-reject")]])
    service_reject = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=llm_reject,
    )
    waiting_reject = service_reject.start_execution(
        "查询我的实际职级",
        "E0002",
        "req-confirm-reject",
        session_id=session_reject.session_id,
        require_confirmation=True,
    )
    assert waiting_reject.record.execution_status is ExecutionStatus.WAITING_CONFIRMATION
    rejected = service_reject.confirm_execution(
        waiting_reject.record.execution_id,
        False,
        "E0002",
        "req-reject",
    )
    assert rejected.record.execution_status is ExecutionStatus.CANCELLED
    assert rejected.record.agent_status == AgentStatus.CANCELLED.value
    assert rejected.result is not None
    assert rejected.result.answer == "已取消本次业务查询。"
    assert executed == []
    assert rejected.result.business_evidence == []
    session_rejected = service_reject.session_manager.get_owned(
        session_reject.session_id,
        "E0002",
    )
    assert [m.content for m in session_rejected.chat_session.history] == [
        "查询我的实际职级",
        "已取消本次业务查询。",
    ]


def test_execution_recovery_rejects_identity_change_and_invalid_evidence(
    monkeypatch,
) -> None:
    executed: list[str] = []
    patch_business_tool(monkeypatch, executed)
    checkpointer = CheckpointerResource(
        backend="memory",
        saver=create_memory_checkpointer(),
    )
    execution_repo = InMemoryExecutionRepository()
    session_repo = InMemorySessionRepository()

    def hook(node_name: str, state: Any) -> None:
        _ = state
        if node_name == "respond":
            raise RuntimeError("failure")

    service_first = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=FakeExecutionLLM([[profile_call()], []]),
        node_hook=hook,
    )
    record = service_first.create_session("agentic", "E0002", "req-create")
    failed = service_first.start_execution(
        "查询我的实际职级",
        "E0002",
        "req-exec",
        session_id=record.session_id,
    )
    assert failed.record.execution_status is ExecutionStatus.FAILED

    changed_identity = FakeIdentityDB(
        {
            "E0002": {
                "employee_id": "E0002",
                "role": "manager",
                "department": "hr",
            }
        }
    )
    service_changed = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=FakeExecutionLLM([[]]),
        db=changed_identity,
    )
    refused = service_changed.resume_execution(
        failed.record.execution_id,
        "E0002",
        "req-resume-changed",
    )
    assert refused.record.execution_status is ExecutionStatus.FAILED
    assert refused.record.error_summary == "identity_changed"
    assert refused.result is None

    service_check = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=FakeExecutionLLM([[]]),
    )
    db = FakeIdentityDB()
    assert service_check._validate_execution_state_evidence(
        {
            "business_evidence": [
                {
                    "status": "success",
                    "result": {"employee_id": "E0002"},
                    "captured_at": 0,
                }
            ]
        },
        db,
        USER,
    ) is False
    assert service_check._validate_execution_state_evidence(
        {
            "business_evidence": [
                {
                    "status": "success",
                    "result": {"employee_id": "E0002"},
                    "captured_at": time.time(),
                }
            ]
        },
        db,
        USER,
    ) is True
    assert service_check._validate_execution_state_evidence(
        {
            "business_evidence": [
                {
                    "status": "success",
                    "result": {"employee_id": "E0011"},
                    "captured_at": time.time(),
                }
            ]
        },
        db,
        USER,
    ) is False


AUTH = ApiAuthConfig({"token-e0002": "E0002", "token-e0011": "E0011"})


def test_execution_api_routes_start_get_confirm_and_owner_checks(monkeypatch) -> None:
    executed: list[str] = []
    patch_business_tool(monkeypatch, executed)
    checkpointer = CheckpointerResource(
        backend="memory",
        saver=create_memory_checkpointer(),
    )
    execution_repo = InMemoryExecutionRepository()
    session_repo = InMemorySessionRepository()
    service = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=FakeExecutionLLM([[profile_call()], []]),
    )
    headers_a = {"Authorization": "Bearer token-e0002"}
    headers_b = {"Authorization": "Bearer token-e0011"}
    with TestClient(create_app(service=service, auth_config=AUTH)) as client:
        created = client.post(
            "/api/v1/sessions",
            json={"mode": "agentic"},
            headers=headers_a,
        )
        assert created.status_code == 201
        session_id = created.json()["session_id"]
        started = client.post(
            "/api/v1/executions",
            json={
                "question": "查询我的实际职级",
                "session_id": session_id,
                "require_confirmation": True,
            },
            headers=headers_a,
        )
        assert started.status_code == 200
        payload = started.json()
        execution_id = payload["execution_id"]
        assert payload["execution_status"] == "waiting_confirmation"
        assert payload["confirmation_required"] is True
        assert payload["thread_id"] == execution_id
        assert payload["thread_id"] != session_id

        assert (
            client.get(
                f"/api/v1/executions/{execution_id}",
                headers=headers_b,
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/v1/executions/{execution_id}/confirm",
                json={"approved": True},
                headers=headers_b,
            ).status_code
            == 403
        )
        confirmed = client.post(
            f"/api/v1/executions/{execution_id}/confirm",
            json={"approved": True},
            headers=headers_a,
        )
        assert confirmed.status_code == 200
        confirmed_payload = confirmed.json()
        assert confirmed_payload["execution_status"] == "completed"
        assert confirmed_payload["agent_status"] == "success"
        assert confirmed_payload["answer"] == "员工实际职级为 P1 [B1]。"
        assert executed == ["get_employee_profile"]
        fetched = client.get(
            f"/api/v1/executions/{execution_id}",
            headers=headers_a,
        )
        assert fetched.status_code == 200
        assert fetched.json()["answer"] == "员工实际职级为 P1 [B1]。"
        assert (
            client.post(
                f"/api/v1/executions/{execution_id}/resume",
                headers=headers_a,
            ).status_code
            == 200
        )


def test_agentic_session_message_uses_execution_checkpointer_when_enabled(
    monkeypatch,
) -> None:
    executed: list[str] = []
    patch_business_tool(monkeypatch, executed)
    checkpointer = CheckpointerResource(
        backend="memory",
        saver=create_memory_checkpointer(),
    )
    execution_repo = InMemoryExecutionRepository()
    session_repo = InMemorySessionRepository()
    service = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=FakeExecutionLLM([[profile_call()], []]),
    )
    record = service.create_session("agentic", "E0002", "req-create")
    result, _ = service.ask_session(
        record.session_id,
        "查询我的实际职级",
        "E0002",
        "req-message",
    )
    assert result.status == AgentStatus.SUCCESS
    assert len(execution_repo._records) == 1
    execution = next(iter(execution_repo._records.values()))
    assert execution.session_id == record.session_id
    assert execution.execution_status is ExecutionStatus.COMPLETED
    assert execution.session_committed is True
    assert executed == ["get_employee_profile"]


def test_concurrent_resume_and_confirm_are_mutually_exclusive(monkeypatch) -> None:
    executed: list[str] = []
    patch_business_tool(monkeypatch, executed)
    checkpointer = CheckpointerResource(
        backend="memory",
        saver=create_memory_checkpointer(),
    )
    execution_repo = InMemoryExecutionRepository()
    session_repo = InMemorySessionRepository()

    fail_once = {"done": False}

    def fail_hook(node_name: str, state: Any) -> None:
        _ = state
        if node_name == "respond" and not fail_once["done"]:
            fail_once["done"] = True
            raise RuntimeError("fail once")

    service_first = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=FakeExecutionLLM([[profile_call()], []]),
        node_hook=fail_hook,
    )
    session_record = service_first.create_session("agentic", "E0002", "req-create")
    failed = service_first.start_execution(
        "查询我的实际职级",
        "E0002",
        "req-exec",
        session_id=session_record.session_id,
    )
    assert failed.record.execution_status is ExecutionStatus.FAILED

    resume_started = threading.Event()
    resume_release = threading.Event()
    hook_calls: list[str] = []

    def blocking_resume_hook(node_name: str, state: Any) -> None:
        _ = state
        if node_name == "respond":
            hook_calls.append(node_name)
            resume_started.set()
            assert resume_release.wait(timeout=5.0)

    llm_resume = FakeExecutionLLM([[]])
    service_resume = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=llm_resume,
        node_hook=blocking_resume_hook,
    )
    resume_results: list[Any] = []
    resume_errors: list[Exception] = []

    def resume_worker() -> None:
        try:
            resume_results.append(
                service_resume.resume_execution(
                    failed.record.execution_id,
                    "E0002",
                    "req-resume",
                )
            )
        except Exception as error:  # noqa: BLE001
            resume_errors.append(error)

    first = threading.Thread(target=resume_worker)
    second = threading.Thread(target=resume_worker)
    first.start()
    assert resume_started.wait(timeout=3.0)
    second.start()
    time.sleep(0.05)
    assert second.is_alive()
    resume_release.set()
    first.join(timeout=5.0)
    second.join(timeout=5.0)
    assert resume_errors == []
    assert len(resume_results) == 2
    assert all(
        outcome.record.execution_status is ExecutionStatus.COMPLETED
        for outcome in resume_results
    )
    assert hook_calls == ["respond"]
    assert llm_resume.structured_count == 1
    session = service_resume.session_manager.get_owned(
        session_record.session_id,
        "E0002",
    )
    assert len(session.chat_session.history) == 2

    # 并发 confirm：只允许一个请求真正恢复并完成
    executed.clear()
    service_wait = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=FakeExecutionLLM([[profile_call()], []]),
    )
    waiting_session = service_wait.create_session(
        "agentic",
        "E0002",
        "req-create-confirm",
    )
    waiting = service_wait.start_execution(
        "查询我的实际职级",
        "E0002",
        "req-wait",
        session_id=waiting_session.session_id,
        require_confirmation=True,
    )
    assert waiting.record.execution_status is ExecutionStatus.WAITING_CONFIRMATION
    confirm_started = threading.Event()
    confirm_release = threading.Event()

    def blocking_confirm_hook(node_name: str, state: Any) -> None:
        _ = state
        if node_name == "respond":
            confirm_started.set()
            assert confirm_release.wait(timeout=5.0)

    llm_confirm = FakeExecutionLLM([[]])
    service_confirm = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=llm_confirm,
        node_hook=blocking_confirm_hook,
    )
    confirm_results: list[Any] = []
    confirm_errors: list[Exception] = []

    def confirm_worker() -> None:
        try:
            confirm_results.append(
                service_confirm.confirm_execution(
                    waiting.record.execution_id,
                    True,
                    "E0002",
                    "req-confirm",
                )
            )
        except Exception as error:  # noqa: BLE001
            confirm_errors.append(error)

    first_confirm = threading.Thread(target=confirm_worker)
    second_confirm = threading.Thread(target=confirm_worker)
    first_confirm.start()
    assert confirm_started.wait(timeout=3.0)
    second_confirm.start()
    time.sleep(0.05)
    assert second_confirm.is_alive()
    confirm_release.set()
    first_confirm.join(timeout=5.0)
    second_confirm.join(timeout=5.0)
    assert len(confirm_results) == 1
    assert len(confirm_errors) == 1
    assert isinstance(confirm_errors[0], ExecutionStateError)
    assert llm_confirm.native_count == 1
    assert llm_confirm.structured_count == 1
    assert executed == ["get_employee_profile"]
    confirm_session = service_confirm.session_manager.get_owned(
        waiting_session.session_id,
        "E0002",
    )
    assert len(confirm_session.chat_session.history) == 2


def test_completed_execution_repairs_session_commit_marker_consistency(
    monkeypatch,
) -> None:
    executed: list[str] = []
    patch_business_tool(monkeypatch, executed)
    checkpointer = CheckpointerResource(
        backend="memory",
        saver=create_memory_checkpointer(),
    )
    execution_repo = InMemoryExecutionRepository()
    session_repo = InMemorySessionRepository()
    service = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=FakeExecutionLLM([[profile_call()], []]),
    )
    session_record = service.create_session("agentic", "E0002", "req-create")
    completed = service.start_execution(
        "查询我的实际职级",
        "E0002",
        "req-exec",
        session_id=session_record.session_id,
    )
    assert completed.record.execution_status is ExecutionStatus.COMPLETED
    assert completed.record.session_committed is True
    execution_id = completed.record.execution_id

    # 模拟 Session Snapshot 丢失提交标记/历史，但 Execution 记录仍标记已提交
    record = service.session_manager.get_owned(
        session_record.session_id,
        "E0002",
    )
    with record.lock:
        acquired = service.session_manager.acquire_owned(
            session_record.session_id,
            "E0002",
        )
        acquired.chat_session.history.clear()
        acquired.chat_session.committed_execution_ids.clear()
        acquired.chat_session.token_usage.clear()
        acquired.chat_session.token_usage_available.clear()
        service.session_manager.release_owned(session_record.session_id, "E0002")

    repaired = service.resume_execution(execution_id, "E0002", "req-repair")
    assert repaired.record.execution_status is ExecutionStatus.COMPLETED
    assert repaired.record.session_committed is True
    session = service.session_manager.get_owned(
        session_record.session_id,
        "E0002",
    )
    assert [m.content for m in session.chat_session.history] == [
        "查询我的实际职级",
        "员工实际职级为 P1 [B1]。",
    ]
    assert execution_id in session.chat_session.committed_execution_ids
    assert session.chat_session.token_usage["agent_answer_total"] == 7

    # 反向不一致：Session 已提交但 Execution 记录标记为 false，不应重复追加
    stored = execution_repo.get(execution_id)
    assert stored is not None
    execution_repo.update(
        stored.model_copy(update={"session_committed": False})
    )
    repaired_reverse = service.resume_execution(
        execution_id,
        "E0002",
        "req-repair-reverse",
    )
    assert repaired_reverse.record.session_committed is True
    session_after = service.session_manager.get_owned(
        session_record.session_id,
        "E0002",
    )
    assert len(session_after.chat_session.history) == 2
    assert session_after.chat_session.token_usage["agent_answer_total"] == 7


@pytest.mark.parametrize(
    "stale_status",
    [ExecutionStatus.RUNNING, ExecutionStatus.FAILED],
)
def test_graph_completed_but_session_uncommitted_resume_commits_once(
    monkeypatch,
    stale_status: ExecutionStatus,
) -> None:
    executed: list[str] = []
    patch_business_tool(monkeypatch, executed)
    checkpointer = CheckpointerResource(
        backend="memory",
        saver=create_memory_checkpointer(),
    )
    execution_repo = InMemoryExecutionRepository()
    session_repo = InMemorySessionRepository()
    llm = FakeExecutionLLM([[profile_call()], []])
    service = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=llm,
    )
    session_record = service.create_session("agentic", "E0002", "req-create")
    completed = service.start_execution(
        "查询我的实际职级",
        "E0002",
        "req-exec",
        session_id=session_record.session_id,
    )
    execution_id = completed.record.execution_id
    # 模拟 Graph 已完成但进程在提交 Session/更新 Execution 前中断
    record = service.session_manager.get_owned(
        session_record.session_id,
        "E0002",
    )
    with record.lock:
        acquired = service.session_manager.acquire_owned(
            session_record.session_id,
            "E0002",
        )
        acquired.chat_session.history.clear()
        acquired.chat_session.committed_execution_ids.clear()
        acquired.chat_session.token_usage.clear()
        acquired.chat_session.token_usage_available.clear()
        service.session_manager.release_owned(session_record.session_id, "E0002")
    stored = execution_repo.get(execution_id)
    assert stored is not None
    execution_repo.update(
        stored.model_copy(
            update={
                "execution_status": stale_status,
                "agent_status": None,
                "session_committed": False,
            }
        )
    )
    structured_before = llm.structured_count
    native_before = llm.native_count
    resumed = service.resume_execution(execution_id, "E0002", "req-recover")
    assert resumed.record.execution_status is ExecutionStatus.COMPLETED
    assert resumed.record.session_committed is True
    assert resumed.result is not None
    assert resumed.result.answer == "员工实际职级为 P1 [B1]。"
    assert llm.structured_count == structured_before
    assert llm.native_count == native_before
    session = service.session_manager.get_owned(
        session_record.session_id,
        "E0002",
    )
    assert len(session.chat_session.history) == 2
    assert execution_id in session.chat_session.committed_execution_ids
    assert session.chat_session.token_usage["agent_answer_total"] == 7


def test_paused_recovery_does_not_overwrite_newer_session_context(
    monkeypatch,
) -> None:
    executed: list[str] = []
    patch_business_tool(monkeypatch, executed)
    checkpointer = CheckpointerResource(
        backend="memory",
        saver=create_memory_checkpointer(),
    )
    execution_repo = InMemoryExecutionRepository()
    session_repo = InMemorySessionRepository()
    service = make_service(
        checkpointer_resource=checkpointer,
        execution_repository=execution_repo,
        session_repository=session_repo,
        llm=FakeExecutionLLM([[profile_call()], []]),
    )
    session_record = service.create_session("agentic", "E0002", "req-create")
    waiting = service.start_execution(
        "查询我的实际职级",
        "E0002",
        "req-wait",
        session_id=session_record.session_id,
        require_confirmation=True,
    )
    assert waiting.record.execution_status is ExecutionStatus.WAITING_CONFIRMATION

    # 暂停期间 Session 被更新：新的历史、结构化上下文和 Token
    newer_context = {
        "target_employee_id": "self",
        "city": "北京",
        "intent": "accommodation_standard",
    }
    newer_result = AgentResult(
        status=AgentStatus.SUCCESS,
        question="新的会话问题",
        intent=AgentIntent.AGENTIC,
        answer="新的会话回答",
        token_usage={"llm_total": 3},
        token_usage_available={"llm_total": True},
        latencies_ms={"total_ms": 1.0},
    )
    record = service.session_manager.get_owned(
        session_record.session_id,
        "E0002",
    )
    with record.lock:
        acquired = service.session_manager.acquire_owned(
            session_record.session_id,
            "E0002",
        )
        acquired.chat_session.structured_context = dict(newer_context)
        acquired.chat_session.commit_result(
            "新的会话问题",
            newer_result,
            execution_id="exec_newer",
        )
        service.session_manager.release_owned(session_record.session_id, "E0002")

    confirmed = service.confirm_execution(
        waiting.record.execution_id,
        True,
        "E0002",
        "req-confirm",
    )
    assert confirmed.record.execution_status is ExecutionStatus.COMPLETED
    session = service.session_manager.get_owned(
        session_record.session_id,
        "E0002",
    )
    assert session.chat_session.structured_context == newer_context
    contents = [message.content for message in session.chat_session.history]
    assert contents[:2] == ["新的会话问题", "新的会话回答"]
    assert contents[-2:] == ["查询我的实际职级", "员工实际职级为 P1 [B1]。"]
    assert {"exec_newer", waiting.record.execution_id}.issubset(
        session.chat_session.committed_execution_ids
    )
    assert session.chat_session.token_usage["llm_total"] == 3
    assert session.chat_session.token_usage["agent_answer_total"] == 7
