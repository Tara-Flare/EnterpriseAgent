"""Phase 4.3.4 工具规划优化与多轮上下文解析测试。"""

from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("langgraph")

from enterpriseagent.agent import (
    AdaptiveChatSession,
    AgentDependencies,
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
from enterpriseagent.schemas.evaluation import DatasetSplit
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


def test_manifest_and_cli_include_planning_and_context_switches() -> None:
    spec = importlib.util.spec_from_file_location(
        "run_evaluation_planning_config",
        PROJECT_ROOT / "scripts" / "run_evaluation.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    from enterpriseagent.evaluation.schemas import Scope, SystemName
    from enterpriseagent.evaluation.storage import config_fingerprint

    base = {
        "split": DatasetSplit.DEV,
        "scope": Scope.COMMON,
        "systems": [SystemName.ADAPTIVE_AGENT],
        "sample_ids": None,
        "limit": 1,
        "seed": 42,
        "strategy": "markdown",
        "top_k": 5,
        "no_reranker": False,
        "adaptive_rag_mode": "naive",
        "enable_evidence_termination": False,
        "project_root": PROJECT_ROOT,
    }
    off = module.build_run_config(
        **base,
        enable_planning_optimization=False,
        enable_context_resolution=False,
    )
    on = module.build_run_config(
        **base,
        enable_planning_optimization=True,
        enable_context_resolution=True,
    )
    assert off["enable_planning_optimization"] is False
    assert off["enable_context_resolution"] is False
    assert on["enable_planning_optimization"] is True
    assert on["enable_context_resolution"] is True
    assert config_fingerprint(off) != config_fingerprint(on)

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
