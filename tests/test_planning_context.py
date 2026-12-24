"""Phase 4.3.4 工具规划优化与多轮上下文解析测试。"""

from __future__ import annotations

import importlib.util
import re
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("langgraph")

from enterpriseagent.agent import (
    AdaptiveChatSession,
    AgentDependencies,
    ChatSession,
    run_adaptive,
    run_agent,
    run_agentic,
)
from enterpriseagent.agent.context import resolve_context
from enterpriseagent.agent.prompt import AGENTIC_DECIDE_SYSTEM_PROMPT
from enterpriseagent.agent.router import (
    AdaptiveRouteDecision,
    RouteName,
    RouteOutcome,
)
from enterpriseagent.rag.schemas import GroundedAnswer, RetrievalResult
from enterpriseagent.schemas.agent import (
    AgentIntent,
    AgentResult,
    AgentStatus,
    ToolName,
)
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.document import DocumentStatus
from enterpriseagent.schemas.llm import (
    ChatMessage,
    ChatRole,
    TokenUsage,
    ToolCall,
    ToolCallResponse,
)
from enterpriseagent.tools.business import (
    BusinessPermissionError,
    UserContext,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
USER = UserContext(
    employee_id="E0002",
    role=Role.EMPLOYEE,
    department=DepartmentId.HR,
)


def make_chunk() -> Chunk:
    content = "P4 员工北京住宿标准为 550 元/晚。"
    return Chunk(
        chunk_id="chk_0000000000000401",
        document_id="FIN-001",
        title="差旅费用管理制度",
        content=content,
        section="二、住宿标准",
        section_index=1,
        version="2.0",
        effective_date=date(2026, 1, 1),
        status=DocumentStatus.ACTIVE,
        allowed_roles=[Role.EMPLOYEE, Role.MANAGER, Role.ADMIN],
        related_documents=[],
        source_path="data/documents/finance/FIN-001_v2.0.md",
        char_start=0,
        char_end=len(content),
        line_start=1,
        line_end=2,
        chunk_index=0,
        strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
        chunk_size=512,
        chunk_overlap=64,
        is_oversized=False,
    )


class FakeRAG:
    def __init__(self) -> None:
        self.settings = SimpleNamespace(
            adaptive_rag_mode="naive",
            enable_evidence_termination=False,
            enable_evidence_verifier=False,
            enable_planning_optimization=False,
            enable_context_resolution=False,
            rag_max_context_chars=6000,
        )
        self.queries: list[str] = []

    def retrieve(self, query, role, **kwargs) -> RetrievalResult:
        self.queries.append(query)
        chunk = make_chunk()
        return RetrievalResult(
            status="success",
            query=query,
            role=Role(role),
            strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
            chunks=[chunk],
            scores={chunk.chunk_id: 0.9},
            token_usage={"query_embedding": 4},
            token_usage_available={"query_embedding": True},
            retrieval_details={"rerank_status": "not_used"},
            latencies_ms={"query_embedding_ms": 1.0, "retrieval_ms": 2.0},
        )

    def answer(self, question, role, **kwargs):
        self.queries.append(question)
        raise AssertionError("knowledge path not used in these tests")


class FakePlanningLLM:
    def __init__(
        self,
        native_calls: list[list[ToolCall]] | None = None,
        *,
        answer: GroundedAnswer | None = None,
    ) -> None:
        self.native_calls = list(native_calls or [])
        self.answer = answer or GroundedAnswer(
            answer="最终答案 [C1][B1]",
            answerable=True,
            citations=["C1", "B1"],
        )
        self.native_count = 0
        self.final_calls = 0
        self.messages_seen: list[list[ChatMessage]] = []

    def chat_with_tools(self, messages, tools, **kwargs) -> ToolCallResponse:
        self.native_count += 1
        self.messages_seen.append(list(messages))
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
        self.final_calls += 1
        return SimpleNamespace(
            data=self.answer,
            usage=TokenUsage(prompt_tokens=4, completion_tokens=3, total_tokens=7),
        )


def make_deps(
    llm: Any,
    *,
    rag: FakeRAG | None = None,
    user: UserContext = USER,
    db: Any = None,
    planning: bool = False,
    context: bool = False,
    termination: bool = False,
) -> AgentDependencies:
    return AgentDependencies(
        llm_client=llm,
        rag_pipeline=rag or FakeRAG(),  # type: ignore[arg-type]
        db_client=db or object(),  # type: ignore[arg-type]
        user_context=user,
        top_k=5,
        current_date=date(2026, 12, 16),
        enable_evidence_termination=termination,
        enable_planning_optimization=planning,
        enable_context_resolution=context,
    )


APPROVAL_RESULT = {
    "approval_id": "APR-0011",
    "expense_id": "EXP-0011",
    "approver_id": "E0011",
    "approver_role": "manager",
    "status": "approved",
    "decision_date": "2026-06-03",
    "comment": "材料齐全，同意报销。",
    "employee_id": "E0016",
    "amount_cny": "220.91",
    "approved_amount_cny": "220.91",
    "expense_status": "approved",
}


def test_single_approval_tool_is_enough_and_profile_lookup_is_suppressed(
    monkeypatch,
) -> None:
    approval_call = ToolCall(
        id="c1",
        name=ToolName.GET_APPROVAL_STATUS.value,
        arguments={"expense_id": "EXP-0011"},
    )
    profile_call = ToolCall(
        id="c2",
        name=ToolName.GET_EMPLOYEE_PROFILE.value,
        arguments={"employee_id": "E0011"},
    )
    llm = FakePlanningLLM(
        [[approval_call], [profile_call]],
        answer=GroundedAnswer(
            answer="审批记录 APR-0011 已批准 [B1]",
            answerable=True,
            citations=["B1"],
        ),
    )
    executed: list[str] = []

    def fake_execute(deps, tool_name, args):
        executed.append(tool_name.value)
        assert tool_name == ToolName.GET_APPROVAL_STATUS
        return APPROVAL_RESULT

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    result = run_agentic(
        "帮我查一下报销 EXP-0011 的审批记录和审批人。",
        make_deps(llm, planning=True),
    )
    assert result.status == AgentStatus.SUCCESS
    assert executed == ["get_approval_status"]
    assert result.planning_optimization_enabled is True
    assert result.executed_tool_call_count == 1
    assert result.requested_tool_call_count == 2
    assert result.skipped_tool_call_count == 1
    assert (
        result.requested_tool_call_count
        == result.executed_tool_call_count + result.skipped_tool_call_count
    )
    assert result.planning_termination_reason == "required_facts_satisfied"
    assert any("工具规划状态" in item.content for item in llm.messages_seen[0])
    assert result.tool_call_purposes
    assert result.tool_call_purposes[0]["tool_name"] == "get_approval_status"


def test_same_batch_profile_call_after_approval_is_suppressed(monkeypatch) -> None:
    approval = ToolCall(
        id="c1",
        name=ToolName.GET_APPROVAL_STATUS.value,
        arguments={"expense_id": "EXP-0011"},
    )
    profile = ToolCall(
        id="c2",
        name=ToolName.GET_EMPLOYEE_PROFILE.value,
        arguments={"employee_id": "E0011"},
    )
    llm = FakePlanningLLM(
        [[approval, profile], []],
        answer=GroundedAnswer(
            answer="审批记录 APR-0011 已批准 [B1]",
            answerable=True,
            citations=["B1"],
        ),
    )
    executed: list[str] = []

    def fake_execute(deps, tool_name, args):
        executed.append(tool_name.value)
        return APPROVAL_RESULT

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    result = run_agentic(
        "帮我查一下报销 EXP-0011 的审批记录和审批人。",
        make_deps(llm, planning=True),
    )
    assert result.status == AgentStatus.SUCCESS
    assert executed == ["get_approval_status"]
    assert result.requested_tool_call_count == 2
    assert result.executed_tool_call_count == 1
    assert result.skipped_tool_call_count == 1
    assert result.retrieval_count == 0
    assert result.requested_retrieval_count == 0


def test_explicit_profile_request_is_not_suppressed(monkeypatch) -> None:
    approval = ToolCall(
        id="c1",
        name=ToolName.GET_APPROVAL_STATUS.value,
        arguments={"expense_id": "EXP-0011"},
    )
    profile = ToolCall(
        id="c2",
        name=ToolName.GET_EMPLOYEE_PROFILE.value,
        arguments={"employee_id": "E0011"},
    )
    llm = FakePlanningLLM(
        [[approval, profile], []],
        answer=GroundedAnswer(
            answer="审批记录与审批人姓名 [B1][B2]",
            answerable=True,
            citations=["B1", "B2"],
        ),
    )
    executed: list[str] = []

    def fake_execute(deps, tool_name, args):
        executed.append(tool_name.value)
        if tool_name == ToolName.GET_APPROVAL_STATUS:
            return APPROVAL_RESULT
        return {
            "employee_id": "E0011",
            "full_name": "审批人姓名",
            "job_level": "P5",
            "role": "manager",
            "department": "finance",
        }

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    result = run_agentic(
        "查报销 EXP-0011 的审批记录和审批人姓名。",
        make_deps(llm, planning=True),
    )
    assert result.status == AgentStatus.SUCCESS
    assert executed == ["get_approval_status", "get_employee_profile"]


def test_legal_multi_condition_task_completes_all_required_facts(
    monkeypatch,
) -> None:
    leave_records_call = ToolCall(
        id="c1",
        name=ToolName.GET_LEAVE_RECORDS.value,
        arguments={},
    )
    llm = FakePlanningLLM(
        [[leave_records_call], [], [], []],
        answer=GroundedAnswer(
            answer="已核对请假记录、年假余额与制度规则 [C1][B1][B2]",
            answerable=True,
            citations=["C1", "B1", "B2"],
        ),
    )
    executed: list[str] = []

    def fake_execute(deps, tool_name, args):
        executed.append(tool_name.value)
        if tool_name == ToolName.GET_LEAVE_RECORDS:
            return [
                {
                    "leave_id": "L0005",
                    "employee_id": "E0002",
                    "leave_type": "sick",
                    "status": "approved",
                    "days": 1,
                }
            ]
        if tool_name == ToolName.GET_LEAVE_BALANCE:
            return {
                "employee_id": "E0002",
                "year": 2026,
                "total_days": 10,
                "used_days": 0,
                "remaining_days": 10,
            }
        raise AssertionError(tool_name)

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    rag = FakeRAG()
    result = run_agentic(
        "请核对我的2026年请假记录：已批准的病假是否消耗年假？结合制度和系统余额给出年假核算结果。",
        make_deps(llm, rag=rag, planning=True),
    )
    assert result.status == AgentStatus.SUCCESS
    assert executed == ["get_leave_records", "get_leave_balance"]
    assert rag.queries
    assert result.executed_tool_call_count == 3
    assert result.requested_tool_call_count == 3
    assert result.skipped_tool_call_count == 0
    assert result.retrieval_count == 1
    assert result.requested_retrieval_count == 1
    assert (
        result.requested_tool_call_count
        == result.executed_tool_call_count + result.skipped_tool_call_count
    )
    assert result.executed_tool_call_count == result.retrieval_count + 2
    assert len(result.tool_call_purposes) == 3
    assert result.planning_termination_reason == "required_facts_satisfied"
    assert result.iterations == 4


def test_permission_denied_remains_terminal_under_planning_optimization(
    monkeypatch,
) -> None:
    call = ToolCall(
        id="c1",
        name=ToolName.GET_APPROVAL_STATUS.value,
        arguments={"expense_id": "EXP-0011"},
    )
    llm = FakePlanningLLM([[call], []])

    def fake_execute(deps, tool_name, args):
        raise BusinessPermissionError("当前用户无权访问该员工数据")

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    result = run_agentic(
        "查一下 EXP-0011 的审批记录。",
        make_deps(llm, planning=True),
    )
    assert result.status == AgentStatus.PERMISSION_DENIED
    assert result.answer == "当前身份无权访问该业务数据。"
    assert result.planning_termination_reason == "permission_denied"
    assert llm.native_count == 1




class FakeRouter:
    def __init__(self, route: RouteName = RouteName.AGENTIC) -> None:
        self.route = route
        self.calls = 0

    def classify(self, *, question, user, history=None) -> RouteOutcome:
        self.calls += 1
        return RouteOutcome(
            decision=AdaptiveRouteDecision(route=self.route, reason="测试路由"),
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            latency_ms=1.0,
            calls=1,
        )


class FakeDirectoryDB:
    def __init__(self, rows: dict[str, dict[str, Any]]) -> None:
        self.rows = rows

    def fetch_one(self, query: str, params: tuple[Any, ...]):
        employee_id = str(params[0])
        row = self.rows.get(employee_id)
        if row is None:
            return None
        if "SELECT employee_id, role, department, status" in query:
            return {"status": "active", **row}
        if "SELECT department" in query:
            return {"department": row["department"]}
        return {"status": "active", **row}


def make_agent_result(
    answer: str = "测试答案",
    *,
    business_evidence: list[dict[str, Any]] | None = None,
) -> AgentResult:
    return AgentResult(
        status=AgentStatus.SUCCESS,
        question="测试问题",
        intent=AgentIntent.AGENTIC,
        answer=answer,
        business_evidence=business_evidence or [],
        token_usage={},
        token_usage_available={},
        latencies_ms={"total_ms": 1.0},
    )


def test_city_switch_inherits_job_level_and_does_not_change_identity() -> None:
    user = UserContext(
        employee_id="E0018",
        role=Role.EMPLOYEE,
        department=DepartmentId.FINANCE,
    )
    db = FakeDirectoryDB(
        {
            "E0018": {
                "employee_id": "E0018",
                "role": "employee",
                "department": "finance",
            }
        }
    )
    captured: list[str] = []

    def agentic_runner(question, deps, **kwargs):
        captured.append(question)
        return make_agent_result()

    session = AdaptiveChatSession(
        make_deps(object(), user=user, db=db, context=True),
        enable_context_resolution=True,
        router=FakeRouter(RouteName.AGENTIC),  # type: ignore[arg-type]
        agentic_runner=agentic_runner,
    )
    session.ask("P4员工去杭州出差，每晚住宿报销上限是多少？")
    assert session.structured_context["job_level"] == "P4"
    assert session.structured_context["city"] == "杭州"
    turn = session.ask("如果换成北京呢？")
    assert captured[-1] == "P4员工去北京出差，每晚住宿报销上限是多少？"
    assert turn.resolved_query == captured[-1]
    assert turn.inherited_conditions["job_level"] == "P4"
    assert turn.updated_conditions == {"city": "北京"}
    assert turn.context_resolution_status == "resolved"
    assert session.deps.user_context.employee_id == "E0018"
    assert session.structured_context["job_level"] == "P4"
    assert session.structured_context["city"] == "北京"


def test_year_switch_inherits_query_target_and_intent() -> None:
    captured: list[str] = []

    def agentic_runner(question, deps, **kwargs):
        captured.append(question)
        return make_agent_result()

    history = [
        ChatMessage(role=ChatRole.USER, content="查询我2025年的年假余额"),
        ChatMessage(role=ChatRole.ASSISTANT, content="2025年剩余10天。"),
    ]
    result = run_adaptive(
        "那2026年呢？",
        make_deps(object()),
        history=history,
        router=FakeRouter(RouteName.AGENTIC),  # type: ignore[arg-type]
        agentic_runner=agentic_runner,
        enable_context_resolution=True,
    )
    assert captured == ["查询我2026年的年假余额是多少？"]
    assert result.resolved_query == captured[0]
    assert result.inherited_conditions["target_employee_id"] == "self"
    assert result.inherited_conditions["intent"] == "leave_balance"
    assert result.updated_conditions == {"year": 2026}
    assert result.context_resolution_status == "resolved"


def test_record_reference_uses_actual_returned_order_not_assistant_claim() -> None:
    captured: list[str] = []

    def agentic_runner(question, deps, **kwargs):
        captured.append(question)
        return make_agent_result()

    prior = [
        {
            "tool_name": "get_expense_claims",
            "arguments": {},
            "status": "success",
            "result": [
                {"expense_id": "EXP-0042"},
                {"expense_id": "EXP-0191"},
            ],
            "computed": None,
        }
    ]
    history = [
        ChatMessage(role=ChatRole.USER, content="查询我最近三条报销记录，列出编号和金额。"),
        ChatMessage(role=ChatRole.ASSISTANT, content="第一条是 EXP-9999。"),
    ]
    result = run_adaptive(
        "第一条的审批结果和审批意见是什么？",
        make_deps(object()),
        history=history,
        prior_business_evidence=prior,
        router=FakeRouter(RouteName.AGENTIC),  # type: ignore[arg-type]
        agentic_runner=agentic_runner,
        enable_context_resolution=True,
    )
    assert captured == ["查询报销 EXP-0042 的审批结果和审批意见是什么？"]
    assert result.resolved_query == captured[0]
    assert result.updated_conditions["expense_id"] == "EXP-0042"
    assert "EXP-9999" not in result.resolved_query


def test_ambiguous_record_reference_requests_clarification_without_tool_call() -> None:
    llm = FakePlanningLLM([[ToolCall(id="c1", name="get_approval_status", arguments={"expense_id": "EXP-0011"})]])
    calls: list[str] = []

    def agentic_runner(question, deps, **kwargs):
        calls.append(question)
        return make_agent_result()

    result = run_adaptive(
        "第一条的审批结果和审批意见是什么？",
        make_deps(llm),
        history=[ChatMessage(role=ChatRole.USER, content="查询最近报销记录")],
        router=FakeRouter(RouteName.AGENTIC),  # type: ignore[arg-type]
        agentic_runner=agentic_runner,
        enable_context_resolution=True,
    )
    assert result.status == AgentStatus.CLARIFICATION_REQUIRED
    assert result.context_resolution_status == "clarification_required"
    assert result.answer
    assert "请明确" in result.answer or "补充" in result.answer
    assert calls == []
    assert llm.native_count == 0
    assert llm.final_calls == 0


def test_feature_off_keeps_original_agentic_prompt_and_profile_behavior(monkeypatch) -> None:
    approval = ToolCall(
        id="c1",
        name=ToolName.GET_APPROVAL_STATUS.value,
        arguments={"expense_id": "EXP-0011"},
    )
    profile = ToolCall(
        id="c2",
        name=ToolName.GET_EMPLOYEE_PROFILE.value,
        arguments={"employee_id": "E0011"},
    )
    llm = FakePlanningLLM(
        [[approval], [profile], []],
        answer=GroundedAnswer(
            answer="审批与档案 [B1][B2]",
            answerable=True,
            citations=["B1", "B2"],
        ),
    )
    executed: list[str] = []

    def fake_execute(deps, tool_name, args):
        executed.append(tool_name.value)
        if tool_name == ToolName.GET_APPROVAL_STATUS:
            return APPROVAL_RESULT
        return {
            "employee_id": "E0011",
            "full_name": "审批人",
            "job_level": "P5",
            "role": "manager",
            "department": "finance",
        }

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    result = run_agentic(
        "帮我查一下报销 EXP-0011 的审批记录和审批人。",
        make_deps(llm, planning=False),
    )
    assert result.status == AgentStatus.SUCCESS
    assert executed == ["get_approval_status", "get_employee_profile"]
    assert result.planning_optimization_enabled is False
    assert result.planning_termination_reason is None
    assert result.context_resolution_enabled is False
    assert result.resolved_query is None
    assert result.inherited_conditions == {}
    assert result.updated_conditions == {}
    assert result.context_resolution_status is None
    assert llm.messages_seen[0][0].content == AGENTIC_DECIDE_SYSTEM_PROMPT
    assert all("工具规划状态" not in item.content for item in llm.messages_seen[0])


def test_feature_off_keeps_original_followup_question() -> None:
    captured: list[str] = []

    def agentic_runner(question, deps, **kwargs):
        captured.append(question)
        return make_agent_result()

    history = [
        ChatMessage(role=ChatRole.USER, content="P4员工去杭州出差，每晚住宿报销上限是多少？"),
        ChatMessage(role=ChatRole.ASSISTANT, content="杭州P4住宿上限450元/晚。"),
    ]
    result = run_adaptive(
        "如果换成北京呢？",
        make_deps(object()),
        history=history,
        router=FakeRouter(RouteName.AGENTIC),  # type: ignore[arg-type]
        agentic_runner=agentic_runner,
        enable_context_resolution=False,
    )
    assert captured == ["如果换成北京呢？"]
    assert result.resolved_query is None
    assert result.context_resolution_enabled is False


def test_run_agent_cli_accepts_planning_and_context_switches() -> None:

    agent_spec = importlib.util.spec_from_file_location(
        "run_agent_planning_cli",
        PROJECT_ROOT / "scripts" / "run_agent.py",
    )
    agent_module = importlib.util.module_from_spec(agent_spec)
    assert agent_spec is not None and agent_spec.loader is not None
    agent_spec.loader.exec_module(agent_module)
    args = agent_module.parse_args(
        [
            "问题",
            "--employee-id",
            "E0002",
            "--mode",
            "adaptive",
            "--enable-planning-optimization",
            "--enable-context-resolution",
        ]
    )
    assert args.enable_planning_optimization is True
    assert args.enable_context_resolution is True


def test_identity_change_clears_structured_context() -> None:
    rows = {
        "E0002": {
            "employee_id": "E0002",
            "role": "employee",
            "department": "hr",
        }
    }
    db = FakeDirectoryDB(rows)
    session = AdaptiveChatSession(
        make_deps(object(), user=USER, db=db, context=True),
        enable_context_resolution=True,
        router=FakeRouter(RouteName.AGENTIC),  # type: ignore[arg-type]
        agentic_runner=lambda q, d, **kw: make_agent_result(),
    )
    session.ask("P4员工去杭州出差，每晚住宿报销上限是多少？")
    assert session.structured_context["job_level"] == "P4"
    rows["E0002"]["role"] = "manager"
    turn = session.ask("如果换成北京呢？")
    assert "job_level" not in turn.inherited_conditions
    assert "job_level" not in session.structured_context
    assert turn.resolved_query == "如果换成北京呢？"


def test_acl_change_clears_structured_context() -> None:
    user = UserContext(
        employee_id="E0011",
        role=Role.MANAGER,
        department=DepartmentId.FINANCE,
    )
    rows = {
        "E0011": {
            "employee_id": "E0011",
            "role": "manager",
            "department": "finance",
        },
        "E0016": {
            "employee_id": "E0016",
            "role": "employee",
            "department": "finance",
        },
    }
    db = FakeDirectoryDB(rows)

    def agentic_runner(question, deps, **kwargs):
        return make_agent_result(
            business_evidence=[
                {
                    "tool_name": "get_employee_profile",
                    "arguments": {},
                    "status": "success",
                    "result": {"employee_id": "E0016", "job_level": "P2"},
                }
            ]
        )

    session = AdaptiveChatSession(
        make_deps(object(), user=user, db=db, context=True),
        enable_context_resolution=True,
        router=FakeRouter(RouteName.AGENTIC),  # type: ignore[arg-type]
        agentic_runner=agentic_runner,
    )
    session.ask("查询 E0016 的2025年年假余额")
    assert session.structured_context["target_employee_id"] == "E0016"
    rows["E0016"]["department"] = "hr"
    turn = session.ask("那2026年呢？")
    assert "target_employee_id" not in turn.inherited_conditions
    assert "target_employee_id" not in session.structured_context
    assert "intent" not in session.structured_context
    assert "年假" not in turn.resolved_query


def test_ttl_expiry_clears_structured_context() -> None:
    db = FakeDirectoryDB(
        {
            "E0002": {
                "employee_id": "E0002",
                "role": "employee",
                "department": "hr",
            }
        }
    )

    def agentic_runner(question, deps, **kwargs):
        return make_agent_result(
            business_evidence=[
                {
                    "tool_name": "get_leave_balance",
                    "arguments": {"year": 2025},
                    "status": "success",
                    "result": {
                        "employee_id": "E0002",
                        "year": 2025,
                        "total_days": 10,
                        "remaining_days": 10,
                    },
                }
            ]
        )

    session = AdaptiveChatSession(
        make_deps(object(), user=USER, db=db, context=True),
        enable_context_resolution=True,
        router=FakeRouter(RouteName.AGENTIC),  # type: ignore[arg-type]
        agentic_runner=agentic_runner,
    )
    session.ask("查询我2025年的年假余额")
    assert session.structured_context["year"] == 2025
    session.business_evidence[-1]["captured_at"] = 0
    turn = session.ask("那2026年呢？")
    assert "target_employee_id" not in turn.inherited_conditions
    assert "target_employee_id" not in session.structured_context
    assert "intent" not in session.structured_context
    assert "年假" not in turn.resolved_query



def test_single_explicit_recent_limit_overrides_expanded_limit(monkeypatch) -> None:
    call = ToolCall(
        id="c1",
        name=ToolName.GET_EXPENSE_CLAIMS.value,
        arguments={"limit": 50},
    )
    llm = FakePlanningLLM([[call]])
    captured: list[dict[str, Any]] = []

    def fake_execute(deps, tool_name, args):
        captured.append(dict(args))
        return [
            {
                "expense_id": "EXP-0191",
                "amount_cny": "428.56",
                "status": "approved",
                "expense_date": "2026-07-30",
                "approved_amount_cny": "428.56",
                "description": "临时办公服务",
            }
        ]

    monkeypatch.setattr("enterpriseagent.agent.nodes._execute_business_tool", fake_execute)
    result = run_agent(
        "查询我最近三条报销记录，列出编号和金额。",
        make_deps(llm),
    )
    assert result.status == AgentStatus.SUCCESS
    assert captured == [{"limit": 3}]


@pytest.mark.parametrize("planning", [False, True])
def test_agentic_explicit_recent_limit_overrides_expanded_limit(
    monkeypatch,
    planning: bool,
) -> None:
    call = ToolCall(
        id="c1",
        name=ToolName.GET_EXPENSE_CLAIMS.value,
        arguments={"limit": 50},
    )
    llm = FakePlanningLLM(
        [[call], []],
        answer=GroundedAnswer(
            answer="最近三条中的第一条为 EXP-0191 [B1]",
            answerable=True,
            citations=["B1"],
        ),
    )
    captured: list[dict[str, Any]] = []

    def fake_execute(deps, tool_name, args):
        captured.append(dict(args))
        assert tool_name == ToolName.GET_EXPENSE_CLAIMS
        return [
            {
                "expense_id": "EXP-0191",
                "employee_id": "E0038",
                "amount_cny": "428.56",
                "status": "approved",
                "expense_date": "2026-07-30",
                "approved_amount_cny": "428.56",
                "description": "临时办公服务",
            }
        ]

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    result = run_agentic(
        "查询我最近三条报销记录，列出编号和金额。",
        make_deps(llm, planning=planning),
    )
    assert result.status == AgentStatus.SUCCESS
    assert captured == [{"limit": 3}]
    assert result.requested_tool_call_count == 1
    assert result.executed_tool_call_count == 1
    assert result.skipped_tool_call_count == 0
    assert result.retrieval_count == 0



def test_accommodation_total_city_switch_inherits_nights_and_actual_level() -> None:
    first = "根据我的实际职级，计算我去上海出差3晚的住宿报销上限。"
    captured: list[str] = []

    def agentic_runner(question, deps, **kwargs):
        captured.append(question)
        return make_agent_result()

    result = run_adaptive(
        "如果换成杭州呢？",
        make_deps(object()),
        history=[ChatMessage(role=ChatRole.USER, content=first)],
        router=FakeRouter(RouteName.AGENTIC),  # type: ignore[arg-type]
        agentic_runner=agentic_runner,
        enable_context_resolution=True,
    )
    assert captured == [result.resolved_query]
    assert "根据我的实际职级" in result.resolved_query
    assert "杭州" in result.resolved_query
    assert "3晚" in result.resolved_query
    assert "总上限" in result.resolved_query
    assert "每晚" not in result.resolved_query
    assert result.inherited_conditions["trip_nights"] == 3
    assert result.inherited_conditions["job_level_reference"] == "actual"
    assert result.inherited_conditions["intent"] == "accommodation_total"
    assert result.updated_conditions == {"city": "杭州"}
    assert result.context_conditions["trip_nights"] == 3
    assert result.context_conditions["target_employee_id"] == "self"


def test_accommodation_nights_switch_updates_nights_preserving_other_context() -> None:
    first = "根据我的实际职级，计算我去上海出差3晚的住宿报销上限。"
    result = run_adaptive(
        "如果改成5晚呢？",
        make_deps(object()),
        history=[ChatMessage(role=ChatRole.USER, content=first)],
        router=FakeRouter(RouteName.AGENTIC),  # type: ignore[arg-type]
        agentic_runner=lambda q, d, **kw: make_agent_result(),
        enable_context_resolution=True,
    )
    assert "上海" in result.resolved_query
    assert "5晚" in result.resolved_query
    assert "3晚" not in result.resolved_query
    assert "总上限" in result.resolved_query
    assert "根据我的实际职级" in result.resolved_query
    assert result.inherited_conditions["city"] == "上海"
    assert result.inherited_conditions["intent"] == "accommodation_total"
    assert result.updated_conditions == {"trip_nights": 5}
    assert result.context_conditions["trip_nights"] == 5


def test_nightly_standard_and_total_cap_are_distinct_intents() -> None:
    nightly = resolve_context(
        question="P4员工去杭州出差，每晚住宿报销上限是多少？",
        history=[],
        prior_business_evidence=[],
        user=USER,
        current_date=date(2026, 12, 17),
    )
    total = resolve_context(
        question="P4员工去杭州出差3晚，计算住宿报销总上限是多少？",
        history=[],
        prior_business_evidence=[],
        user=USER,
        current_date=date(2026, 12, 17),
    )
    assert nightly.conditions["intent"] == "accommodation_standard"
    assert "每晚" in nightly.resolved_query
    assert total.conditions["intent"] == "accommodation_total"
    assert "总上限" in total.resolved_query
    assert "3晚" in total.resolved_query
    assert nightly.conditions["intent"] != total.conditions["intent"]
    assert "trip_nights" not in nightly.conditions
    assert total.conditions["trip_nights"] == 3


@pytest.mark.parametrize(
    ("question", "expected_fragment"),
    [
        ("计算我去上海出差的住宿总上限。", "住宿晚数"),
        ("根据我的实际职级，计算我去上海出差0晚的住宿报销上限。", "1-30"),
        ("根据我的实际职级，计算我去上海出差31晚的住宿报销上限。", "1-30"),
    ],
)
def test_accommodation_total_missing_or_invalid_nights_requests_clarification(
    question: str,
    expected_fragment: str,
) -> None:
    result = resolve_context(
        question=question,
        history=[],
        prior_business_evidence=[],
        user=USER,
        current_date=date(2026, 12, 17),
    )
    assert result.status == "clarification_required"
    assert expected_fragment in (result.clarification or "")


def test_identity_change_clears_inherited_nights_context() -> None:
    rows = {
        "E0002": {
            "employee_id": "E0002",
            "role": "employee",
            "department": "hr",
        }
    }
    db = FakeDirectoryDB(rows)
    session = AdaptiveChatSession(
        make_deps(object(), user=USER, db=db, context=True),
        enable_context_resolution=True,
        router=FakeRouter(RouteName.AGENTIC),  # type: ignore[arg-type]
        agentic_runner=lambda q, d, **kw: make_agent_result(),
    )
    session.ask("根据我的实际职级，计算我去上海出差3晚的住宿报销上限。")
    assert session.structured_context["trip_nights"] == 3
    assert session.structured_context["intent"] == "accommodation_total"
    rows["E0002"]["role"] = "manager"
    turn = session.ask("如果换成杭州呢？")
    assert "trip_nights" not in session.structured_context
    assert "intent" not in session.structured_context
    assert "trip_nights" not in turn.inherited_conditions
    assert "3晚" not in turn.resolved_query
    assert turn.context_resolution_status == "clarification_required"


def _profile_db_rows() -> dict[str, dict[str, Any]]:
    return {
        "E0002": {
            "employee_id": "E0002",
            "role": "employee",
            "department": "hr",
        }
    }


def test_actual_level_profile_query_after_hypothesis_switches_task() -> None:
    captured: list[str] = []
    db = FakeDirectoryDB(_profile_db_rows())
    session = AdaptiveChatSession(
        make_deps(object(), user=USER, db=db, context=True),
        enable_context_resolution=True,
        router=FakeRouter(RouteName.AGENTIC),  # type: ignore[arg-type]
        agentic_runner=lambda q, d, **kw: captured.append(q) or make_agent_result(),
    )
    questions = [
        "我的实际职级是什么？",
        "我在北京出差的住宿报销标准是多少？",
        "那上海呢？",
        "如果住5晚呢？",
        "如果是P5员工呢？",
        "我的实际职级是什么？",
    ]
    turns = [session.ask(question) for question in questions]
    assert captured == [
        "我的实际职级是什么？",
        "根据我的实际职级，去北京出差，每晚住宿报销上限是多少？",
        "根据我的实际职级，去上海出差，每晚住宿报销上限是多少？",
        "根据我的实际职级，去上海出差5晚，每晚住宿报销上限是多少？",
        "P5员工去上海出差5晚，每晚住宿报销上限是多少？",
        "我的实际职级是什么？",
    ]
    last = turns[-1]
    assert last.resolved_query == "我的实际职级是什么？"
    assert last.context_conditions == {
        "target_employee_id": "self",
        "job_level_reference": "actual",
        "intent": "employee_profile",
    }
    assert "P5" not in last.resolved_query
    assert "上海" not in last.resolved_query
    assert "5晚" not in last.resolved_query
    assert session.structured_context == last.context_conditions
    for key in ("city", "trip_nights", "job_level", "job_level_source"):
        assert key not in session.structured_context


def test_hypothesis_level_can_return_to_actual_level_for_accommodation() -> None:
    captured: list[str] = []
    db = FakeDirectoryDB(_profile_db_rows())
    session = AdaptiveChatSession(
        make_deps(object(), user=USER, db=db, context=True),
        enable_context_resolution=True,
        router=FakeRouter(RouteName.AGENTIC),  # type: ignore[arg-type]
        agentic_runner=lambda q, d, **kw: captured.append(q) or make_agent_result(),
    )
    for question in (
        "我在北京出差的住宿报销标准是多少？",
        "那上海呢？",
        "如果住5晚呢？",
        "如果是P5员工呢？",
    ):
        session.ask(question)
    turn = session.ask("那按我的实际职级算呢？")
    assert turn.resolved_query == "根据我的实际职级，去上海出差5晚，每晚住宿报销上限是多少？"
    assert captured[-1] == turn.resolved_query
    assert "P5" not in turn.resolved_query
    assert turn.context_conditions == {
        "target_employee_id": "self",
        "city": "上海",
        "intent": "accommodation_standard",
        "trip_nights": 5,
        "job_level_reference": "actual",
    }
    assert turn.inherited_conditions["city"] == "上海"
    assert turn.inherited_conditions["trip_nights"] == 5
    assert "job_level" not in turn.context_conditions
    assert "job_level_source" not in turn.context_conditions
    assert "job_level" not in session.structured_context
    assert "job_level_source" not in session.structured_context


@pytest.mark.parametrize(
    ("question", "expected_intent"),
    [
        ("我的实际职级是什么？", "employee_profile"),
        ("我的部门是什么？", "employee_profile"),
        ("我还有多少年假？", "leave_balance"),
    ],
)
def test_independent_business_question_does_not_inherit_accommodation_task(
    question: str,
    expected_intent: str,
) -> None:
    prior = {
        "target_employee_id": "self",
        "job_level_reference": "actual",
        "city": "上海",
        "intent": "accommodation_standard",
        "trip_nights": 5,
        "job_level": "P5",
        "job_level_source": "user_hypothesis",
    }
    result = resolve_context(
        question=question,
        history=[],
        prior_business_evidence=[],
        user=USER,
        current_date=date(2026, 12, 17),
        prior_context=prior,
    )
    assert result.status == "resolved"
    assert result.resolved_query == question
    assert result.conditions["target_employee_id"] == "self"
    assert result.conditions["intent"] == expected_intent
    for key in ("city", "trip_nights", "job_level", "job_level_source"):
        assert key not in result.conditions
    assert result.inherited_conditions == {}


def test_valid_prior_profile_evidence_is_reused_without_requery(monkeypatch) -> None:
    prior = [
        {
            "tool_name": "get_employee_profile",
            "arguments": {},
            "status": "success",
            "result": {
                "employee_id": "E0002",
                "full_name": "文辉",
                "job_level": "P1",
                "department": "hr",
                "role": "employee",
            },
            "computed": None,
        }
    ]
    llm = FakePlanningLLM(
        [[]],
        answer=GroundedAnswer(
            answer="你的实际职级为 P1 [B1]",
            answerable=True,
            citations=["B1"],
        ),
    )

    def fail_execute(*args):
        raise AssertionError("有效历史档案证据可用时不应重复调用档案工具")

    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        fail_execute,
    )
    result = run_agentic(
        "我的实际职级是什么？",
        make_deps(llm, planning=True),
        prior_business_evidence=prior,
    )
    assert result.status == AgentStatus.SUCCESS
    assert result.executed_tool_call_count == 0
    assert llm.native_count == 1
    assert result.answer == "你的实际职级为 P1 [B1]"
    assert [item.label for item in result.business_sources] == ["B1"]


def test_expired_profile_evidence_triggers_profile_requery(monkeypatch) -> None:
    rows = _profile_db_rows()
    db = FakeDirectoryDB(rows)
    llm = FakePlanningLLM(
        [[], [], [], []],
        answer=GroundedAnswer(
            answer="你的实际职级为 P1 [B1]",
            answerable=True,
            citations=["B1"],
        ),
    )
    calls: list[str] = []

    def fake_execute(deps, tool_name, args):
        calls.append(tool_name.value)
        assert tool_name == ToolName.GET_EMPLOYEE_PROFILE
        return {
            "employee_id": "E0002",
            "full_name": "文辉",
            "job_level": "P1",
            "department": "hr",
            "role": "employee",
        }

    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        fake_execute,
    )
    session = ChatSession(
        AgentDependencies(
            llm_client=llm,  # type: ignore[arg-type]
            rag_pipeline=FakeRAG(),  # type: ignore[arg-type]
            db_client=db,  # type: ignore[arg-type]
            user_context=USER,
            top_k=5,
            current_date=date(2026, 12, 16),
            enable_planning_optimization=True,
        )
    )
    first = session.ask("我的实际职级是什么？")
    assert first.status == AgentStatus.SUCCESS
    assert calls == ["get_employee_profile"]
    assert len(session.business_evidence) == 1

    session.business_evidence[-1]["captured_at"] = 0
    second = session.ask("我的实际职级是什么？")
    assert second.status == AgentStatus.SUCCESS
    assert calls == ["get_employee_profile", "get_employee_profile"]
    assert len(session.business_evidence) == 1
    assert second.answer == "你的实际职级为 P1 [B1]"


# ---------------------------------------------------------------------------
# P6.5 多轮上下文继承定向回归
# ---------------------------------------------------------------------------

_TEST_ACCOMMODATION_STANDARDS = {
    "北京": {"junior": 400, "mid": 550, "expert": 800},
    "上海": {"junior": 400, "mid": 500, "expert": 800},
    "深圳": {"junior": 350, "mid": 500, "expert": 750},
}
_TEST_LEVEL_GROUP = {
    "P1": "junior",
    "P2": "junior",
    "P3": "junior",
    "P4": "mid",
    "P5": "mid",
    "P6": "mid",
    "P7": "expert",
    "P8": "expert",
}
_TEST_ACTUAL_LEVEL = {"E0002": "P1", "E0006": "P5"}


def _test_accommodation_answer(question: str, deps: AgentDependencies) -> str:
    """测试用确定性回答器：验证有效上下文确实传到了执行路径。"""

    city = next(
        (name for name in _TEST_ACCOMMODATION_STANDARDS if name in question),
        None,
    )
    nights_match = re.search(r"(\d+)\s*晚", question)
    level_match = re.search(r"P[1-8]", question)
    level = (
        level_match.group(0)
        if level_match is not None
        else _TEST_ACTUAL_LEVEL.get(deps.user_context.employee_id)
    )
    if city is None or nights_match is None or level is None:
        return "缺少必要条件"
    nights = int(nights_match.group(1))
    group = _TEST_LEVEL_GROUP[level]
    amount = _TEST_ACCOMMODATION_STANDARDS[city][group] * nights
    return f"住宿报销总上限为 {amount} 元"


def _context_session(
    *,
    employee_id: str = "E0002",
    captured: list[str] | None = None,
    fail_on_call: bool = False,
) -> AdaptiveChatSession:
    db = FakeDirectoryDB(
        {
            employee_id: {
                "employee_id": employee_id,
                "role": "employee",
                "department": "hr" if employee_id == "E0002" else "finance",
            }
        }
    )
    user = UserContext(
        employee_id=employee_id,
        role=Role.EMPLOYEE,
        department=(
            DepartmentId.HR if employee_id == "E0002" else DepartmentId.FINANCE
        ),
    )

    def runner(question: str, deps: AgentDependencies, **kwargs):
        _ = kwargs
        if fail_on_call:
            raise AssertionError("需要澄清时不应调用执行路径")
        if captured is not None:
            captured.append(question)
        return make_agent_result(_test_accommodation_answer(question, deps))

    return AdaptiveChatSession(
        make_deps(object(), user=user, db=db, context=True),
        enable_context_resolution=True,
        router=FakeRouter(RouteName.AGENTIC),  # type: ignore[arg-type]
        agentic_runner=runner,
    )


@pytest.mark.parametrize(
    ("employee_id", "expected_turns"),
    [
        ("E0002", ("2000", "1200", "2400")),
        ("E0006", ("2750", "1500", "2400")),
    ],
)
def test_accommodation_city_nights_and_hypothesis_level_inherit(
    employee_id: str,
    expected_turns: tuple[str, str, str],
) -> None:
    session = _context_session(employee_id=employee_id)
    first = session.ask("根据我的实际职级，去北京出差5晚最多能报销多少钱？")
    assert expected_turns[0] in first.answer
    second = session.ask("那如果改成上海出差3晚呢？")
    assert expected_turns[1] in second.answer
    assert second.resolved_query == (
        "根据我的实际职级，去上海出差3晚，计算住宿报销总上限是多少？"
    )
    assert second.inherited_conditions["job_level_reference"] == "actual"
    assert second.updated_conditions["trip_nights"] == 3
    assert second.updated_conditions["city"] == "上海"

    third = session.ask("如果我是P8呢？")
    assert expected_turns[2] in third.answer
    assert third.resolved_query == "P8员工去上海出差3晚，计算住宿报销总上限是多少？"
    assert third.context_conditions["city"] == "上海"
    assert third.context_conditions["trip_nights"] == 3
    assert third.context_conditions["job_level"] == "P8"
    assert third.context_conditions["job_level_source"] == "user_hypothesis"
    assert "job_level_reference" not in third.context_conditions
    assert session.deps.user_context.employee_id == employee_id
    assert session.structured_context["job_level"] == "P8"


def test_accommodation_beijing_nights_then_hypothesis_p8() -> None:
    session = _context_session()
    session.ask("根据我的实际职级，去北京出差5晚最多能报销多少钱？")
    turn = session.ask("如果我是P8呢？")
    assert turn.resolved_query == "P8员工去北京出差5晚，计算住宿报销总上限是多少？"
    assert "4000" in turn.answer
    assert turn.context_conditions["city"] == "北京"
    assert turn.context_conditions["trip_nights"] == 5


def test_accommodation_shanghai_nights_then_hypothesis_p6() -> None:
    session = _context_session()
    session.ask("根据我的实际职级，去上海出差3晚最多能报销多少钱？")
    turn = session.ask("如果我是P6呢？")
    assert turn.resolved_query == "P6员工去上海出差3晚，计算住宿报销总上限是多少？"
    assert "1500" in turn.answer
    assert turn.context_conditions["job_level"] == "P6"


def test_accommodation_city_switch_inherits_nights() -> None:
    session = _context_session()
    session.ask("根据我的实际职级，去上海出差3晚最多能报销多少钱？")
    turn = session.ask("那如果改成深圳呢？")
    assert turn.resolved_query == (
        "根据我的实际职级，去深圳出差3晚，计算住宿报销总上限是多少？"
    )
    assert turn.inherited_conditions["trip_nights"] == 3
    assert turn.updated_conditions == {"city": "深圳"}
    assert "1050" in turn.answer


def test_accommodation_actual_level_restores_and_clears_hypothesis() -> None:
    session = _context_session()
    session.ask("根据我的实际职级，去上海出差3晚最多能报销多少钱？")
    hypothetical = session.ask("如果我是P8呢？")
    assert hypothetical.context_conditions["job_level"] == "P8"
    restored = session.ask("按我的实际职级计算")
    assert restored.resolved_query == (
        "根据我的实际职级，去上海出差3晚，计算住宿报销总上限是多少？"
    )
    assert "1200" in restored.answer
    assert restored.context_conditions["job_level_reference"] == "actual"
    assert "job_level" not in restored.context_conditions
    assert "job_level_source" not in restored.context_conditions
    assert "job_level" not in session.structured_context
    assert "job_level_source" not in session.structured_context


def test_accommodation_to_leave_query_does_not_inherit_travel_conditions() -> None:
    session = _context_session()
    session.ask("根据我的实际职级，去北京出差5晚最多能报销多少钱？")
    turn = session.ask("我今年还剩多少天年假？")
    assert turn.context_conditions["intent"] == "leave_balance"
    assert turn.context_conditions["year"] == 2026
    for key in (
        "city",
        "trip_nights",
        "job_level",
        "job_level_source",
        "job_level_reference",
    ):
        assert key not in turn.context_conditions
    assert "北京" not in turn.resolved_query
    assert "5晚" not in turn.resolved_query


def test_new_session_hypothesis_level_does_not_fabricate_city_or_nights() -> None:
    turn = _context_session(fail_on_call=True).ask("如果我是P8呢？")
    assert turn.status == AgentStatus.CLARIFICATION_REQUIRED
    assert turn.context_resolution_status == "clarification_required"
    assert "城市" not in turn.resolved_query
    assert "晚" not in turn.resolved_query

    city_missing = _context_session(fail_on_call=True).ask(
        "如果我是P8，去北京出差最多能报销多少钱？"
    )
    assert city_missing.status == AgentStatus.CLARIFICATION_REQUIRED
    assert "住宿晚数" in city_missing.answer
    assert "实际住宿费用" not in city_missing.answer

    nights_missing = _context_session(fail_on_call=True).ask(
        "如果我是P8，出差5晚最多能报销多少钱？"
    )
    assert nights_missing.status == AgentStatus.CLARIFICATION_REQUIRED
    assert "出差城市" in nights_missing.answer
    assert "费用" not in nights_missing.answer


def test_different_employees_and_sessions_keep_context_isolated() -> None:
    first = _context_session(employee_id="E0002")
    second = _context_session(employee_id="E0002")
    third = _context_session(employee_id="E0006")
    first.ask("根据我的实际职级，去北京出差5晚最多能报销多少钱？")
    assert first.structured_context["city"] == "北京"
    assert second.structured_context == {}
    assert third.structured_context == {}

    second_turn = second.ask("如果我是P8呢？")
    third_turn = third.ask("那如果改成上海呢？")
    assert second_turn.status == AgentStatus.CLARIFICATION_REQUIRED
    assert third_turn.status == AgentStatus.CLARIFICATION_REQUIRED
    assert second.structured_context == {}
    assert third.structured_context == {}
    assert first.structured_context["city"] == "北京"
    assert first.structured_context["trip_nights"] == 5


def test_expense_computed_evidence_has_business_language_and_compliance_prompt() -> None:
    from enterpriseagent.agent.agentic import build_agentic_context
    from enterpriseagent.agent.prompt import AGENTIC_ANSWER_SYSTEM_PROMPT

    context = build_agentic_context(
        [],
        [
            {
                "tool_name": "get_expense_claims",
                "arguments": {"category": "travel"},
                "status": "success",
                "result": [
                    {
                        "expense_id": "EXP-0003",
                        "amount_cny": "2118.41",
                        "approved_amount_cny": "2000.00",
                        "accommodation_cap_cny": "2000.00",
                        "trip_nights": 5,
                    }
                ],
                "computed": {
                    "complete": False,
                    "constraint_violations": ["amount_exceeds_recorded_cap"],
                    "invalid_amount_count": 0,
                    "invalid_approved_count": 0,
                    "invalid_cap_count": 0,
                    "invalid_nights_count": 0,
                },
            }
        ],
        max_chars=6000,
    )
    assert "现有报销数据汇总不完整或存在业务约束冲突" in context.text
    assert "存在申报金额超过记录住宿上限的情况" in context.text
    assert "不要直接输出内部字段名" in context.text
    assert "金额/制度标准合规" in AGENTIC_ANSWER_SYSTEM_PROMPT
    assert "审批流程合规" in AGENTIC_ANSWER_SYSTEM_PROMPT
    assert "审批状态" in AGENTIC_ANSWER_SYSTEM_PROMPT
    assert "实际付款状态" in AGENTIC_ANSWER_SYSTEM_PROMPT
    assert "不得直接输出 complete" in AGENTIC_ANSWER_SYSTEM_PROMPT


def test_api_efficient_default_session_enables_context_resolution() -> None:
    from enterpriseagent.api.schemas import ModeName
    from enterpriseagent.api.service import MODE_CONFIGS, ApiService

    deps = make_deps(object(), context=False)
    service = ApiService.__new__(ApiService)
    session = service._default_session(deps, MODE_CONFIGS[ModeName.EFFICIENT])
    assert isinstance(session, AdaptiveChatSession)
    assert session._adaptive_enable_context_resolution is True

    # 会话构建必须遵循 ModeConfig，不再硬编码覆盖关闭配置
    from enterpriseagent.api.service import ModeConfig

    disabled_config = ModeConfig(
        name=ModeName.EFFICIENT,
        label="禁用 Context",
        description="test",
        execution="adaptive",
        knowledge_mode="naive",
        enable_context_resolution=False,
    )
    disabled_session = service._default_session(deps, disabled_config)
    assert isinstance(disabled_session, AdaptiveChatSession)
    assert disabled_session._adaptive_enable_context_resolution is False

def test_required_facts_include_profile_and_expense_for_expense_compliance() -> None:
    from enterpriseagent.agent.planning import required_facts

    deps = SimpleNamespace(current_date=date(2026, 12, 24), default_year=None)
    facts = required_facts(
        "核对EXP-0003报销金额是否符合制度，并说明审批状态、流程合规及付款状态。",
        deps,
    )
    tools = {fact.tool_name for fact in facts}
    assert {
        "get_approval_status",
        "get_expense_claims",
        "get_employee_profile",
        "search_knowledge",
    }.issubset(tools)

def test_expense_compliance_profile_call_is_not_suppressed() -> None:
    from enterpriseagent.agent.planning import should_suppress_unnecessary_call

    suppress, reason = should_suppress_unnecessary_call(
        tool_name="get_employee_profile",
        question="核对EXP-0003报销金额是否符合制度，并说明审批状态、流程合规及付款状态。",
        state={
            "business_evidence": [
                {
                    "status": "success",
                    "tool_name": "get_approval_status",
                    "result": {"approval_id": "APR-0003"},
                }
            ]
        },
    )
    assert suppress is False
    assert reason is None
