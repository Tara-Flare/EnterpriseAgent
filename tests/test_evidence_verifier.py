"""Phase 4.3.3 Evidence Verifier 在线幻觉控制测试。"""

from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("langgraph")

from enterpriseagent.agent import AdaptiveChatSession, AgentDependencies, run_adaptive
from enterpriseagent.agent.router import (
    AdaptiveRouteDecision,
    RouteName,
    RouteOutcome,
)
from enterpriseagent.agent.verifier import (
    EVIDENCE_REPAIR_PROMPT_VERSION,
    EVIDENCE_VERIFIER_MAX_REPAIR_ATTEMPTS,
    EVIDENCE_VERIFIER_PROMPT_VERSION,
    EVIDENCE_VERIFIER_TEMPERATURE,
    EvidenceVerifierOutput,
    VerifierIssue,
    VerifierVerdict,
    build_verifier_evidence,
    deterministic_verify,
    verify_answer,
)
from enterpriseagent.evaluation.schemas import Scope, SystemName
from enterpriseagent.rag.schemas import CitationRef, GroundedAnswer
from enterpriseagent.schemas.agent import (
    AgentIntent,
    AgentResult,
    AgentStatus,
    BusinessEvidenceRef,
    ToolName,
)
from enterpriseagent.schemas.chunk import Chunk
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.evaluation import DatasetSplit
from enterpriseagent.schemas.llm import ChatMessage, TokenUsage
from enterpriseagent.tools.business import UserContext

PROJECT_ROOT = Path(__file__).resolve().parents[1]
USER = UserContext(
    employee_id="E0002",
    role=Role.EMPLOYEE,
    department=DepartmentId.HR,
)


def make_citation(label: str = "C1", chunk_id: str = "chk-1") -> CitationRef:
    return CitationRef(
        label=label,
        chunk_id=chunk_id,
        document_id="FIN-001",
        title="差旅费用管理制度",
        section="二、住宿标准",
        version="2.0",
        source_path="data/documents/finance/FIN-001_v2.0.md",
        char_start=0,
        char_end=20,
        line_start=1,
        line_end=2,
    )


def make_business_source(label: str = "B1") -> BusinessEvidenceRef:
    return BusinessEvidenceRef(
        label=label,
        tool_name=ToolName.GET_APPROVAL_STATUS,
        arguments={"expense_id": "EXP-0011"},
        source_ids=["APR-0011", "EXP-0011"],
        status="success",
    )


def make_result(
    answer: str,
    *,
    status: AgentStatus = AgentStatus.SUCCESS,
    citations: list[CitationRef] | None = None,
    business_evidence: list[dict[str, Any]] | None = None,
    business_sources: list[BusinessEvidenceRef] | None = None,
    knowledge_chunks: list[Chunk] | None = None,
    tool_result: Any = None,
) -> AgentResult:
    return AgentResult(
        status=status,
        question="验证问题",
        intent=AgentIntent.AGENTIC,
        answer=answer,
        citations=citations or [],
        business_evidence=business_evidence or [],
        business_sources=business_sources or [],
        knowledge_chunks=knowledge_chunks or [],
        tool_result=tool_result,
        token_usage={"agent_decide_total": 10},
        token_usage_available={"agent_decide_total": True},
        latencies_ms={"total_ms": 100.0},
    )


def approval_evidence(
    expense_id: str = "EXP-0011",
    *,
    approved_amount: str = "220.91",
    status: str = "approved",
    category: str = "office",
) -> dict[str, Any]:
    return {
        "tool_name": "get_approval_status",
        "arguments": {"expense_id": expense_id},
        "status": "success",
        "result": {
            "approval_id": f"APR-{expense_id.split('-')[1]}",
            "expense_id": expense_id,
            "approver_id": "E0011",
            "employee_id": "E0016",
            "amount_cny": "220.91" if expense_id == "EXP-0011" else "4649.47",
            "approved_amount_cny": approved_amount,
            "status": status,
            "expense_status": status,
            "category": category,
            "decision_date": "2026-06-03",
        },
        "computed": None,
    }


def issue(
    verdict: VerifierVerdict,
    fact: str = "事实问题",
    *,
    requires_repair: bool = True,
) -> VerifierIssue:
    return VerifierIssue(
        verdict=verdict,
        fact=fact,
        evidence_ids=["E1"],
        reason="验证理由",
        requires_repair=requires_repair,
    )


class FakeVerifierLLM:
    def __init__(
        self,
        verifier_responses: list[Any] | None = None,
        repair_responses: list[Any] | None = None,
    ) -> None:
        self.verifier_responses = list(verifier_responses or [])
        self.repair_responses = list(repair_responses or [])
        self.verifier_calls = 0
        self.repair_calls = 0
        self.prompts: list[tuple[Any, list[Any]]] = []

    def structured_chat(self, messages, response_model, **kwargs):
        self.prompts.append((response_model, list(messages)))
        if response_model is EvidenceVerifierOutput:
            item = (
                self.verifier_responses[self.verifier_calls]
                if self.verifier_calls < len(self.verifier_responses)
                else EvidenceVerifierOutput(verdict=VerifierVerdict.PASS)
            )
            self.verifier_calls += 1
            if isinstance(item, Exception):
                raise item
            return SimpleNamespace(
                data=item,
                usage=TokenUsage(
                    prompt_tokens=5,
                    completion_tokens=2,
                    total_tokens=7,
                    usage_available=True,
                ),
            )
        if response_model is GroundedAnswer:
            item = (
                self.repair_responses[self.repair_calls]
                if self.repair_calls < len(self.repair_responses)
                else GroundedAnswer(
                    answer="无法根据现有授权证据确认该结论。",
                    answerable=False,
                    citations=[],
                )
            )
            self.repair_calls += 1
            if isinstance(item, Exception):
                raise item
            return SimpleNamespace(
                data=item,
                usage=TokenUsage(
                    prompt_tokens=4,
                    completion_tokens=3,
                    total_tokens=7,
                    usage_available=True,
                ),
            )
        raise AssertionError(f"unexpected response model: {response_model}")


def test_correct_answer_passes_and_records_verifier_cost() -> None:
    result = make_result(
        "制度规定住宿报销上限按每晚标准乘以实际晚数 [C1]。",
        citations=[make_citation()],
    )
    llm = FakeVerifierLLM([EvidenceVerifierOutput(verdict=VerifierVerdict.PASS)])
    verified = verify_answer("住宿金额规则是什么？", USER, result, llm)  # type: ignore[arg-type]

    assert verified.status == AgentStatus.SUCCESS
    assert verified.verification_status == "passed"
    assert verified.answer == result.answer
    assert verified.verifier_calls == 1
    assert verified.repair_attempted is False
    assert verified.repair_success is False
    assert verified.contradiction_count == 0
    assert verified.unsupported_claim_count == 0
    assert verified.verifier_token_usage["verifier_total"] == 7
    assert verified.token_usage["verifier_total"] == 7
    assert verified.token_usage["agent_decide_total"] == 10
    assert verified.latencies_ms["verifier_ms"] > 0
    assert verified.latencies_ms["total_ms"] > 100.0
    prompt = "\n".join(
        item.content if isinstance(item, ChatMessage) else str(item)
        for item in llm.prompts[0][1]
    )
    assert "住宿金额规则是什么？" in prompt
    assert "employee_id=E0002" in prompt
    assert "reference_answer" not in prompt
    assert "answer_keypoints" not in prompt
    assert "sample_id" not in prompt


def test_deterministic_checks_catch_amount_category_entity_payment_zero_and_citation() -> None:
    amount_result = make_result(
        "EXP-0011 的批准金额为 999 元。",
        business_evidence=[approval_evidence()],
    )
    issues = deterministic_verify(amount_result)
    assert any(item.verdict == VerifierVerdict.CONTRADICTION for item in issues)

    category_result = make_result(
        "EXP-0041 的费用类别为差旅。",
        business_evidence=[approval_evidence("EXP-0041", category="meals")],
    )
    assert any(
        item.verdict == VerifierVerdict.CONTRADICTION
        for item in deterministic_verify(category_result)
    )

    wrong_entity_result = make_result(
        "EXP-0011 的批准金额为 4649.47 元。",
        business_evidence=[
            approval_evidence("EXP-0011", approved_amount="220.91"),
            approval_evidence("EXP-0012", approved_amount="4649.47"),
        ],
    )
    assert any(
        item.verdict == VerifierVerdict.CONTRADICTION
        for item in deterministic_verify(wrong_entity_result)
    )

    status_result = make_result(
        "EXP-0011 的审批状态为 rejected。",
        business_evidence=[approval_evidence()],
    )
    assert any(
        item.verdict == VerifierVerdict.CONTRADICTION
        and "状态" in item.fact
        for item in deterministic_verify(status_result)
    )

    payment_result = make_result(
        "EXP-0011 审批状态为 approved，已经付款。",
        business_evidence=[approval_evidence()],
    )
    payment_issues = deterministic_verify(payment_result)
    assert any(
        item.verdict == VerifierVerdict.UNSUPPORTED_CLAIM
        and "付款" in item.fact
        for item in payment_issues
    )
    unpaid_result = make_result(
        "EXP-0011 审批状态为 approved，已经付款。",
        business_evidence=[
            {
                **approval_evidence(),
                "result": {
                    **approval_evidence()["result"],
                    "payment_status": "unpaid",
                    "paid": False,
                },
            }
        ],
    )
    assert any(
        item.verdict == VerifierVerdict.UNSUPPORTED_CLAIM
        and "付款" in item.fact
        for item in deterministic_verify(unpaid_result)
    )
    paid_result = make_result(
        "EXP-0011 审批状态为 approved，已经付款。",
        business_evidence=[
            {
                **approval_evidence(),
                "result": {
                    **approval_evidence()["result"],
                    "payment_status": "paid",
                },
            }
        ],
    )
    assert not any(
        "付款" in item.fact for item in deterministic_verify(paid_result)
    )

    zero_result = make_result(
        "2025 年余额为0天。",
        business_evidence=[
            {
                "tool_name": "get_leave_balance",
                "arguments": {"year": 2025},
                "status": "not_found",
                "result": None,
            }
        ],
    )
    zero_issues = deterministic_verify(zero_result)
    assert any(
        item.verdict == VerifierVerdict.CONTRADICTION and "零" in item.fact
        for item in zero_issues
    )

    bad_citation_result = make_result("制度说明 [C9]。", citations=[make_citation()])
    assert any(
        item.verdict == VerifierVerdict.UNSUPPORTED_CLAIM
        for item in deterministic_verify(bad_citation_result)
    )


def test_verifier_evidence_only_uses_authorized_fields_and_computed() -> None:
    result = make_result(
        "答案 [C1]",
        citations=[make_citation()],
        business_evidence=[
            {
                "tool_name": "get_expense_claims",
                "arguments": {"category": "travel"},
                "status": "success",
                "result": [{"expense_id": "EXP-0003", "amount_cny": "2118.41"}],
                "computed": {
                    "complete": False,
                    "constraint_violations": ["amount_exceeds_recorded_cap"],
                },
            },
            {
                "tool_name": "get_leave_balance",
                "arguments": {"employee_id": "E0094"},
                "status": "permission_denied",
                "result": {"secret_balance": 999},
            },
        ],
    )
    text = build_verifier_evidence(result)
    assert "complete" in text
    assert "amount_exceeds_recorded_cap" in text
    assert "EXP-0003" in text
    assert "secret_balance" not in text
    assert "不可信数据" in text


def test_permission_denied_is_skipped_and_not_rewritten() -> None:
    result = make_result(
        "当前身份无权访问该业务数据。",
        status=AgentStatus.PERMISSION_DENIED,
    )
    llm = FakeVerifierLLM([RuntimeError("should not be called")])
    verified = verify_answer("查询 E0094 年假", USER, result, llm)  # type: ignore[arg-type]
    assert verified.status == AgentStatus.PERMISSION_DENIED
    assert verified.answer == result.answer
    assert verified.verification_status == "skipped"
    assert verified.verifier_calls == 0
    assert llm.verifier_calls == 0
    assert verified.token_usage == result.token_usage


def test_uncertain_verdict_returns_safe_refusal() -> None:
    result = make_result("制度说明 [C1]。", citations=[make_citation()])
    llm = FakeVerifierLLM(
        [
            EvidenceVerifierOutput(
                verdict=VerifierVerdict.UNCERTAIN,
                issues=[issue(VerifierVerdict.UNCERTAIN, "证据不足", requires_repair=False)],
            )
        ]
    )
    verified = verify_answer("问题", USER, result, llm)  # type: ignore[arg-type]
    assert verified.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert verified.answer == "无法根据现有授权证据确认该结论。"
    assert verified.verification_status == "uncertain"
    assert verified.repair_attempted is False
    assert verified.verifier_calls == 1
    assert verified.citations == []
    assert verified.business_sources == []


@pytest.mark.parametrize(
    "response",
    [
        RuntimeError("verifier unavailable"),
        {"verdict": "invalid", "issues": []},
    ],
)
def test_verifier_exception_and_invalid_structure_record_error(response: Any) -> None:
    result = make_result("制度说明 [C1]。", citations=[make_citation()])
    llm = FakeVerifierLLM([response])
    verified = verify_answer("问题", USER, result, llm)  # type: ignore[arg-type]
    assert verified.status == AgentStatus.ERROR
    assert verified.verification_status == "error"
    assert verified.verification_error
    assert verified.answer == "证据验证服务异常，无法确认该回答。"
    assert verified.verifier_calls == 1
    assert verified.repair_attempted is False
    assert "verifier_total" not in verified.verifier_token_usage
    assert verified.verifier_token_usage_available["verifier_total"] is False


def test_repair_once_success_accumulates_tokens_latency_and_calls() -> None:
    result = make_result(
        "EXP-0011 的批准金额为 999 元。",
        business_evidence=[approval_evidence()],
    )
    llm = FakeVerifierLLM(
        verifier_responses=[
            EvidenceVerifierOutput(
                verdict=VerifierVerdict.CONTRADICTION,
                issues=[issue(VerifierVerdict.CONTRADICTION, "金额矛盾")],
                requires_repair=True,
            ),
            EvidenceVerifierOutput(verdict=VerifierVerdict.PASS),
        ],
        repair_responses=[
            GroundedAnswer(
                answer="EXP-0011 的批准金额为 220.91 元。",
                answerable=True,
                citations=[],
            )
        ],
    )
    verified = verify_answer("EXP-0011 批准金额是多少？", USER, result, llm)  # type: ignore[arg-type]

    assert verified.status == AgentStatus.SUCCESS
    assert verified.verification_status == "repaired"
    assert verified.answer == "EXP-0011 的批准金额为 220.91 元。"
    assert verified.repair_attempted is True
    assert verified.repair_success is True
    assert verified.verifier_calls == 2
    assert verified.contradiction_count >= 1
    assert llm.verifier_calls == 2
    assert llm.repair_calls == 1
    assert verified.token_usage["verifier_prompt"] == 10
    assert verified.token_usage["verifier_completion"] == 4
    assert verified.token_usage["verifier_total"] == 14
    assert verified.token_usage["repair_prompt"] == 4
    assert verified.token_usage["repair_completion"] == 3
    assert verified.token_usage["repair_total"] == 7
    assert verified.verifier_token_usage["verifier_total"] == 14
    assert verified.verifier_token_usage["repair_total"] == 7
    assert verified.verifier_token_usage_available["verifier_total"] is True
    assert verified.verifier_token_usage_available["repair_total"] is True
    assert verified.latencies_ms["verifier_ms"] > 0
    assert verified.latencies_ms["repair_ms"] > 0
    assert verified.latencies_ms["total_ms"] > 100.0
    assert verified.verifier_latency_ms > 0
    assert verified.latencies_ms["total_ms"] == pytest.approx(
        100.0 + verified.verifier_latency_ms,
        abs=0.01,
    )


def test_repair_still_wrong_blocks_and_never_outputs_incorrect_fact() -> None:
    result = make_result(
        "EXP-0011 的批准金额为 999 元。",
        business_evidence=[approval_evidence()],
    )
    llm = FakeVerifierLLM(
        verifier_responses=[
            EvidenceVerifierOutput(
                verdict=VerifierVerdict.CONTRADICTION,
                issues=[issue(VerifierVerdict.CONTRADICTION, "金额矛盾")],
                requires_repair=True,
            ),
            EvidenceVerifierOutput(
                verdict=VerifierVerdict.CONTRADICTION,
                issues=[issue(VerifierVerdict.CONTRADICTION, "修正后仍矛盾")],
                requires_repair=True,
            ),
        ],
        repair_responses=[
            GroundedAnswer(
                answer="EXP-0011 的批准金额为 888 元。",
                answerable=True,
                citations=[],
            )
        ],
    )
    verified = verify_answer("EXP-0011 批准金额是多少？", USER, result, llm)  # type: ignore[arg-type]

    assert verified.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert verified.verification_status == "blocked"
    assert verified.answer == "无法根据现有授权证据确认该结论。"
    assert "888" not in verified.answer
    assert verified.repair_attempted is True
    assert verified.repair_success is False
    assert verified.verifier_calls == 2
    assert verified.contradiction_count >= 2
    assert verified.citations == []
    assert verified.business_sources == []


def test_semantic_unsupported_citation_triggers_repair_and_unanswerable_refusal() -> None:
    result = make_result(
        "制度规定住宿上限为 9999 元 [C1]。",
        citations=[make_citation()],
    )
    llm = FakeVerifierLLM(
        verifier_responses=[
            EvidenceVerifierOutput(
                verdict=VerifierVerdict.UNSUPPORTED_CLAIM,
                issues=[issue(VerifierVerdict.UNSUPPORTED_CLAIM, "引用不支持结论")],
                requires_repair=True,
            ),
            EvidenceVerifierOutput(verdict=VerifierVerdict.PASS),
        ],
        repair_responses=[
            GroundedAnswer(
                answer="现有证据不足以确认住宿上限。",
                answerable=False,
                citations=[],
            )
        ],
    )
    verified = verify_answer("住宿上限是多少？", USER, result, llm)  # type: ignore[arg-type]

    assert verified.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert verified.verification_status == "repaired"
    assert verified.answer == "无法根据现有授权证据确认该结论。"
    assert "9999" not in verified.answer
    assert verified.repair_attempted is True
    assert verified.repair_success is True
    assert verified.verifier_calls == 2
    assert verified.citations == []
    assert verified.business_sources == []


def test_adaptive_verifier_integration_maps_repair_citations_and_tokens() -> None:
    router = FakeAdaptiveRouter(RouteName.AGENTIC)
    result = make_result(
        "错误答案 [C1]。",
        citations=[make_citation()],
    )
    llm = FakeVerifierLLM(
        verifier_responses=[
            EvidenceVerifierOutput(
                verdict=VerifierVerdict.CONTRADICTION,
                issues=[issue(VerifierVerdict.CONTRADICTION, "答案矛盾")],
                requires_repair=True,
            ),
            EvidenceVerifierOutput(verdict=VerifierVerdict.PASS),
        ],
        repair_responses=[
            GroundedAnswer(
                answer="验证后答案 [C1]。",
                answerable=True,
                citations=["C1"],
            )
        ],
    )
    agentic_calls: list[dict[str, Any]] = []

    def agentic_runner(question, dependencies, **kwargs):
        agentic_calls.append(kwargs)
        return result

    adaptive = run_adaptive(
        "验证问题",
        AgentDependencies(
            llm_client=llm,  # type: ignore[arg-type]
            rag_pipeline=FakeRAG(),  # type: ignore[arg-type]
            db_client=object(),  # type: ignore[arg-type]
            user_context=USER,
            top_k=5,
            current_date=date(2026, 12, 16),
        ),
        router=router,  # type: ignore[arg-type]
        single_runner=lambda q, d: make_result("single"),
        agentic_runner=agentic_runner,
        enable_evidence_verifier=True,
    )
    assert adaptive.verification_status == "repaired"
    assert adaptive.final_path == "agentic"
    assert adaptive.answer == "验证后答案 [C1]。"
    assert [item.label for item in adaptive.citations] == ["C1"]
    assert adaptive.token_usage["verifier_total"] == 14
    assert adaptive.token_usage["repair_total"] == 7
    assert len(agentic_calls) == 1


def test_feature_flag_off_keeps_original_adaptive_result_unchanged() -> None:
    router = FakeAdaptiveRouter(RouteName.AGENTIC)
    llm = FakeVerifierLLM([RuntimeError("should not be called")])
    result = make_result("原始答案，不调用验证器。")
    adaptive = run_adaptive(
        "验证问题",
        AgentDependencies(
            llm_client=llm,  # type: ignore[arg-type]
            rag_pipeline=FakeRAG(),  # type: ignore[arg-type]
            db_client=object(),  # type: ignore[arg-type]
            user_context=USER,
            top_k=5,
            current_date=date(2026, 12, 16),
        ),
        router=router,  # type: ignore[arg-type]
        single_runner=lambda q, d: make_result("single"),
        agentic_runner=lambda q, d, **kw: result,
        enable_evidence_verifier=False,
    )
    assert adaptive.answer == result.answer
    assert adaptive.status == result.status
    assert adaptive.verification_status is None
    assert adaptive.verifier_calls == 0
    assert adaptive.verifier_token_usage == {}
    assert "verifier_total" not in adaptive.token_usage
    assert llm.verifier_calls == 0
    assert llm.repair_calls == 0


def test_adaptive_chat_session_saves_only_verified_answer() -> None:
    rows = {
        "E0002": {"employee_id": "E0002", "role": "employee", "department": "hr"},
    }
    db = FakeSessionDB(rows)
    router = FakeAdaptiveRouter(RouteName.AGENTIC)
    result = make_result("错误候选答案 [C1]。", citations=[make_citation()])
    llm = FakeVerifierLLM(
        verifier_responses=[
            EvidenceVerifierOutput(
                verdict=VerifierVerdict.CONTRADICTION,
                issues=[issue(VerifierVerdict.CONTRADICTION, "候选错误")],
                requires_repair=True,
            ),
            EvidenceVerifierOutput(verdict=VerifierVerdict.PASS),
        ],
        repair_responses=[
            GroundedAnswer(
                answer="最终验证答案 [C1]。",
                answerable=True,
                citations=["C1"],
            )
        ],
    )
    session = AdaptiveChatSession(
        AgentDependencies(
            llm_client=llm,  # type: ignore[arg-type]
            rag_pipeline=FakeRAG(),  # type: ignore[arg-type]
            db_client=db,  # type: ignore[arg-type]
            user_context=USER,
            top_k=5,
            current_date=date(2026, 12, 16),
        ),
        router=router,  # type: ignore[arg-type]
        single_runner=lambda q, d: make_result("single"),
        agentic_runner=lambda q, d, **kw: result,
        enable_evidence_verifier=True,
    )
    turn = session.ask("多轮验证问题")
    assert turn.answer == "最终验证答案 [C1]。"
    assert turn.verification_status == "repaired"
    assert session.history[0].content == "多轮验证问题"
    assert session.history[1].content == "最终验证答案 [C1]。"
    assert all("错误候选答案" not in item.content for item in session.history)
    assert turn.session_token_usage["verifier_total"] == 14
    assert turn.session_token_usage["repair_total"] == 7


def test_adaptive_manifest_and_fingerprint_record_verifier_switch_model_and_prompts() -> None:
    spec = importlib.util.spec_from_file_location(
        "run_evaluation_verifier_config",
        PROJECT_ROOT / "scripts" / "run_evaluation.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    from enterpriseagent.evaluation.storage import config_fingerprint

    base_kwargs = {
        "split": DatasetSplit.DEV,
        "scope": Scope.COMMON,
        "systems": [SystemName.ADAPTIVE_AGENT],
        "sample_ids": None,
        "limit": 1,
        "seed": 42,
        "strategy": "markdown_structure",
        "top_k": 5,
        "no_reranker": False,
        "adaptive_rag_mode": "naive",
        "enable_evidence_termination": False,
        "project_root": PROJECT_ROOT,
    }
    off = module.build_run_config(
        **base_kwargs,
        enable_evidence_verifier=False,
        verifier_model="test-model",
    )
    on = module.build_run_config(
        **base_kwargs,
        enable_evidence_verifier=True,
        verifier_model="test-model",
    )
    other_model = module.build_run_config(
        **base_kwargs,
        enable_evidence_verifier=True,
        verifier_model="other-model",
    )
    assert off["enable_evidence_verifier"] is False
    assert on["enable_evidence_verifier"] is True
    assert on["verifier_model"] == "test-model"
    assert on["verifier_prompt_version"] == EVIDENCE_VERIFIER_PROMPT_VERSION
    assert on["verifier_repair_prompt_version"] == EVIDENCE_REPAIR_PROMPT_VERSION
    assert on["verifier_temperature"] == EVIDENCE_VERIFIER_TEMPERATURE
    assert on["verifier_max_repair_attempts"] == EVIDENCE_VERIFIER_MAX_REPAIR_ATTEMPTS
    assert config_fingerprint(off) != config_fingerprint(on)
    assert config_fingerprint(on) != config_fingerprint(other_model)


class FakeAdaptiveRouter:
    def __init__(self, route: RouteName) -> None:
        self.route = route
        self.calls = 0

    def classify(self, *, question, user, history=None) -> RouteOutcome:
        self.calls += 1
        return RouteOutcome(
            decision=AdaptiveRouteDecision(route=self.route, reason="测试路由"),
            usage=TokenUsage(prompt_tokens=6, completion_tokens=2, total_tokens=8),
            latency_ms=4.0,
            calls=1,
        )


class FakeRAG:
    def __init__(self) -> None:
        self.settings = SimpleNamespace(
            adaptive_rag_mode="naive",
            enable_evidence_termination=False,
            enable_evidence_verifier=True,
            rag_max_context_chars=6000,
        )


class FakeSessionDB:
    def __init__(self, rows: dict[str, dict[str, Any]]) -> None:
        self.rows = rows

    def fetch_one(self, query: str, params: tuple[Any, ...]):
        row = self.rows.get(str(params[0]))
        return {"status": "active", **row} if row else None


def test_verifier_detects_missing_accommodation_total_and_repairs_once() -> None:
    question = "根据我的实际职级，去杭州出差3晚，计算住宿报销总上限是多少？"
    result = make_result(
        "杭州 P1 员工每晚住宿标准为 300 元/晚 [C1]。",
        citations=[make_citation()],
    )
    issues = deterministic_verify(result, question=question)
    assert any(
        item.verdict == VerifierVerdict.UNSUPPORTED_CLAIM
        and "总上限" in item.fact
        for item in issues
    )

    llm = FakeVerifierLLM(
        verifier_responses=[
            EvidenceVerifierOutput(verdict=VerifierVerdict.PASS),
            EvidenceVerifierOutput(verdict=VerifierVerdict.PASS),
        ],
        repair_responses=[
            GroundedAnswer(
                answer="杭州 P1 员工每晚住宿标准为 300 元/晚，3晚住宿总上限为 900 元 [C1]。",
                answerable=True,
                citations=["C1"],
            )
        ],
    )
    verified = verify_answer(question, USER, result, llm)  # type: ignore[arg-type]
    assert verified.status == AgentStatus.SUCCESS
    assert verified.verification_status == "repaired"
    assert verified.repair_attempted is True
    assert verified.repair_success is True
    assert verified.unsupported_claim_count >= 1
    assert "900" in verified.answer and "3晚" in verified.answer
    assert verified.verifier_calls == 2
    assert llm.repair_calls == 1
    prompt = "\n".join(
        item.content if hasattr(item, "content") else str(item)
        for item in llm.prompts[0][1]
    )
    assert "实际职级" in prompt
    assert "3晚" in prompt
    assert "总上限" in prompt


def test_verifier_blocks_correct_but_incomplete_answer_when_repair_still_incomplete() -> None:
    question = "根据我的实际职级，去杭州出差3晚，计算住宿报销总上限是多少？"
    result = make_result(
        "杭州 P1 员工每晚住宿标准为 300 元/晚 [C1]。",
        citations=[make_citation()],
    )
    llm = FakeVerifierLLM(
        verifier_responses=[
            EvidenceVerifierOutput(verdict=VerifierVerdict.PASS),
            EvidenceVerifierOutput(verdict=VerifierVerdict.PASS),
        ],
        repair_responses=[
            GroundedAnswer(
                answer="杭州 P1 员工每晚住宿标准为 300 元/晚 [C1]。",
                answerable=True,
                citations=["C1"],
            )
        ],
    )
    verified = verify_answer(question, USER, result, llm)  # type: ignore[arg-type]
    assert verified.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert verified.verification_status == "blocked"
    assert verified.answer == "无法根据现有授权证据确认该结论。"
    assert "300" not in verified.answer
    assert verified.repair_attempted is True
    assert verified.repair_success is False
    assert verified.unsupported_claim_count >= 2


def test_complete_accommodation_total_answer_passes_completeness_check() -> None:
    question = "根据我的实际职级，去杭州出差3晚，计算住宿报销总上限是多少？"
    result = make_result(
        "杭州 P1 员工每晚住宿标准为 300 元/晚，3晚住宿总上限为 900 元 [C1]。",
        citations=[make_citation()],
    )
    issues = deterministic_verify(result, question=question)
    assert not any("总上限" in item.fact for item in issues)
