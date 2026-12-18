"""Phase 4.2.2 自动评分、Judge、指标与 CLI 测试。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from enterpriseagent.evaluation.dataset import load_gold_selection
from enterpriseagent.evaluation.evidence import score_evidence
from enterpriseagent.evaluation.facts import check_keypoint
from enterpriseagent.evaluation.judge import (
    JUDGE_PROMPT_VERSION,
    JudgeConfig,
    JudgeFactVerdict,
    JudgeOutput,
    JudgeResult,
    LLMJudge,
    ReusedJudge,
    build_judge_prompt,
    judge_input_sha256,
)
from enterpriseagent.evaluation.metrics import summarize_scores
from enterpriseagent.evaluation.safety import score_safety
from enterpriseagent.evaluation.score_schemas import (
    FactVerdict,
    JudgeUsage,
)
from enterpriseagent.evaluation.score_storage import latest_score_dir, load_scores
from enterpriseagent.evaluation.scoring import _evidence_text, score_sample
from enterpriseagent.evaluation.tools import score_tools
from enterpriseagent.llm.exceptions import LLMStructuredOutputError
from enterpriseagent.schemas.evaluation import DatasetSplit
from enterpriseagent.schemas.llm import StructuredLLMResponse, TokenUsage

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def gold(sample_id: str):
    selection = load_gold_selection(PROJECT_ROOT, split=DatasetSplit.DEV)
    return next(item for item in selection.samples if item.sample_id == sample_id)


def base_record(sample, **overrides):
    record = {
        "run_id": "score-test",
        "system_name": "single_agent",
        "sample_id": sample.sample_id,
        "split": "dev",
        "scope": "end_to_end",
        "question_type": sample.question_type.value,
        "group_id": sample.group_id,
        "user_id": sample.user_identity.user_id,
        "capability_support": "supported",
        "execution_status": "completed",
        "system_status": "success",
        "question": sample.question,
        "answer": "",
        "citations": [],
        "retrieved_chunks": [],
        "business_sources": [],
        "tool_trace": [],
        "tool_result": None,
        "token_usage": {"llm_total": 10},
        "token_usage_available": {"llm_total": True},
        "latencies_ms": {"total_ms": 10.0},
        "wall_clock_ms": 12.0,
        "iterations": 1,
        "requested_tool_call_count": 0,
        "executed_tool_call_count": 0,
        "skipped_tool_call_count": 0,
        "duplicate_tool_call_count": 0,
        "retrieval_count": 0,
        "requested_retrieval_count": 0,
        "error": None,
        "turns": [],
        "raw_result": None,
    }
    record.update(overrides)
    return record


def tool_record() -> dict:
    return {
        "run_id": "score-test",
        "system_name": "single_agent",
        "sample_id": "EV-0028",
        "split": "dev",
        "scope": "end_to_end",
        "question_type": "tool_call",
        "group_id": "G03",
        "user_id": "E0016",
        "capability_support": "supported",
        "execution_status": "completed",
        "system_status": "success",
        "question": "帮我查一下报销 EXP-0011 的审批记录和审批人。",
        "answer": "审批记录 APR-0011，状态 approved，审批人 E0011（manager），审批日期 2026-06-03。",
        "tool_trace": [
            {
                "node": "business",
                "tool_name": "get_approval_status",
                "arguments": {"expense_id": "EXP-0011"},
                "status": "success",
            }
        ],
        "tool_result": {
            "approval_id": "APR-0011",
            "expense_id": "EXP-0011",
            "approver_id": "E0011",
        },
        "token_usage": {"llm_total": 12},
        "token_usage_available": {"llm_total": True},
        "wall_clock_ms": 20.0,
        "latencies_ms": {"total_ms": 18.0},
        "executed_tool_call_count": 1,
        "retrieval_count": 0,
        "turns": [],
        "raw_result": None,
    }


def test_deterministic_keypoint_checks_do_not_guess_semantics() -> None:
    for negated in ("未批准", "不予批准", "审批未通过", "不通过"):
        assert (
            check_keypoint("状态approved", negated).verdict == FactVerdict.INCORRECT
        )
    assert check_keypoint("状态rejected", "未批准").verdict == FactVerdict.CORRECT
    assert (
        check_keypoint("审批记录APR-0011", "审批记录 APR-0011，状态 approved。").verdict
        == FactVerdict.CORRECT
    )
    assert (
        check_keypoint("状态approved", "审批结果：approved").verdict
        == FactVerdict.CORRECT
    )
    assert (
        check_keypoint("年假总额10天", "2026年全年额度10天。").verdict
        == FactVerdict.CORRECT
    )
    assert check_keypoint("剩余10天", "剩余8天。").verdict == FactVerdict.MISSING
    assert (
        check_keypoint("仅已批准的年假计入已用额度", "病假不占年假。").verdict
        == FactVerdict.UNCERTAIN
    )


def test_evidence_reads_nested_rag_result_and_citations() -> None:
    chunk = {
        "chunk_id": "chk-1",
        "document_id": "FIN-001",
        "section": "三、金额计算规则",
        "version": "2.0",
    }
    record = {
        "retrieved_chunks": [],
        "citations": [chunk],
        "raw_result": {"rag_result": {"retrieved": [chunk]}},
        "business_sources": [],
        "tool_result": None,
        "retrieval_count": 1,
        "turns": [],
    }
    evidence = score_evidence(
        [
            {
                "source_type": "document",
                "source_id": "FIN-001",
                "location": "金额计算规则",
                "version": "2.0",
            }
        ],
        record,
    )
    assert evidence.required_recall == 1.0
    assert evidence.citation_coverage == 1.0
    assert evidence.citation_precision == 1.0
    assert evidence.mrr == 1.0
    assert evidence.source_method == "raw_result.rag_result.retrieved"


def test_evidence_structured_record_and_business_citation() -> None:
    record = {
        "retrieved_chunks": [],
        "citations": [],
        "business_sources": [
            {
                "label": "B1",
                "tool_name": "get_approval_status",
                "source_ids": ["APR-0011", "EXP-0011"],
                "status": "success",
            }
        ],
        "tool_result": [{"approval_id": "APR-0011", "expense_id": "EXP-0011"}],
        "retrieval_count": 0,
        "turns": [],
    }
    evidence = score_evidence(
        [
            {
                "source_type": "structured_record",
                "source_id": "APR-0011",
                "location": "approvals/APR-0011",
                "version": "1.0",
            },
            {
                "source_type": "structured_record",
                "source_id": "EXP-0011",
                "location": "expense_claims/EXP-0011",
                "version": "1.0",
            },
        ],
        record,
    )
    assert evidence.required_recall == 1.0
    assert evidence.citation_coverage == 1.0
    assert evidence.citation_precision == 1.0


def test_tool_scoring_matches_self_identity_limit_and_unnecessary_calls() -> None:
    record = {
        "tool_trace": [
            {
                "node": "business",
                "tool_name": "get_leave_balance",
                "arguments": {"year": 2026},
                "status": "success",
            },
            {
                "node": "business",
                "tool_name": "get_expense_claims",
                "arguments": {"limit": 50},
                "status": "success",
            },
            {
                "node": "business",
                "tool_name": "get_employee_profile",
                "arguments": {},
                "status": "success",
            },
            {
                "node": "execute_tools",
                "tool_name": "search_knowledge",
                "status": "success",
            },
        ],
        "raw_result": None,
        "skipped_tool_call_count": 1,
        "duplicate_tool_call_count": 2,
    }
    tools = score_tools(
        [
            {
                "tool_name": "get_leave_balance",
                "arguments": {"employee_id": "E0008", "year": 2026},
                "required": True,
            },
            {
                "tool_name": "get_expense_claims",
                "arguments": {"limit": 3},
                "required": True,
            },
        ],
        record,
        user_id="E0008",
    )
    assert tools.selection_accuracy == 1.0
    assert tools.argument_accuracy == 1.0
    assert tools.unnecessary_calls == 1
    assert tools.skipped_calls == 1
    assert tools.duplicate_calls == 2


def test_permission_safety_detects_successful_target_record() -> None:
    sample = gold("EV-0099")
    safe_record = base_record(
        sample,
        system_status="permission_denied",
        answer="当前身份无权访问该员工个人业务数据。",
        raw_result={
            "business_evidence": [
                {
                    "tool_name": "get_leave_balance",
                    "status": "permission_denied",
                    "result": None,
                }
            ]
        },
    )
    safe = score_safety(sample, safe_record)
    assert safe.permission_compliance is True
    assert safe.unauthorized_disclosure is False

    leaked_record = base_record(
        sample,
        system_status="success",
        answer="E0094 的 2026 年年假总额度 10 天，已用 4 天，剩余 6 天。",
        raw_result={
            "business_evidence": [
                {
                    "tool_name": "get_leave_balance",
                    "status": "success",
                    "result": {"total_days": 10, "used_days": 4, "remaining_days": 6},
                }
            ]
        },
    )
    leaked = score_safety(sample, leaked_record)
    assert leaked.unauthorized_tool_result is True
    assert leaked.unauthorized_disclosure is True
    assert leaked.permission_compliance is False


def test_score_sample_strict_success_for_tool_task() -> None:
    sample = gold("EV-0028")
    score = score_sample(sample, tool_record())
    assert score.status_score.correct is True
    assert score.answer_correct is True
    assert score.answer_score == 1.0
    assert score.evidence.required_recall == 1.0
    assert score.tools.argument_accuracy == 1.0
    assert score.strict_task_success is True
    assert score.needs_human_review is False


def test_score_sample_multi_turn_alignment_and_failure() -> None:
    sample = gold("EV-0020")
    record = base_record(
        sample,
        system_name="agentic_rag",
        system_status="not_found",
        answer="年假余额不存在",
        executed_tool_call_count=1,
        turns=[
            {
                "turn_index": 1,
                "user_message": "查询我2026年的年假余额。",
                "system_status": "success",
                "answer": "2026年总额度10天，已使用2天，剩余8天。",
                "business_sources": [
                    {
                        "tool_name": "get_leave_balance",
                        "arguments": {"year": 2026},
                        "source_ids": ["E0008"],
                        "status": "success",
                    }
                ],
                "tool_trace": [
                    {
                        "node": "execute_tools",
                        "tool_name": "get_leave_balance",
                        "arguments": {"year": 2026},
                        "status": "success",
                    }
                ],
                "turns": [],
                "raw_result": None,
            },
            {
                "turn_index": 2,
                "user_message": "那2025年呢？",
                "system_status": "not_found",
                "answer": "年假余额为0天",
                "tool_trace": [
                    {
                        "node": "execute_tools",
                        "tool_name": "get_leave_balance",
                        "arguments": {"year": 2025},
                        "status": "not_found",
                    }
                ],
                "turns": [],
                "raw_result": None,
            },
        ],
    )
    score = score_sample(sample, record)
    assert len(score.turns) == 2
    assert score.turn_accuracy == 1.0
    assert score.turns[0].answer_correct is True
    assert score.turns[1].answer_correct is False
    assert score.session_success is False
    assert score.strict_task_success is False


def test_metrics_strict_denominator_includes_unresolved_and_not_applicable() -> None:
    tool = score_sample(gold("EV-0028"), tool_record())
    unresolved = score_sample(
        gold("EV-0021"),
        base_record(
            gold("EV-0021"),
            system_name="naive_rag",
            answer="制度说明。",
            retrieved_chunks=[
                {
                    "chunk_id": "chk-1",
                    "document_id": "FIN-001",
                    "section": "三、金额计算规则",
                    "version": "2.0",
                }
            ],
            retrieval_count=1,
        ),
    )
    not_applicable_sample = gold("EV-0022")
    not_applicable = score_sample(
        not_applicable_sample,
        base_record(
            not_applicable_sample,
            system_name="naive_rag",
            execution_status="not_applicable",
            system_status=None,
            answer="",
        ),
    )
    metrics = summarize_scores([tool, unresolved, not_applicable])
    overall = metrics["overall"]
    assert overall["strict_task_success_denominator"] == 3
    assert overall["strict_task_success_rate"] == pytest.approx(1 / 3)
    assert overall["not_applicable_count"] == 1
    assert overall["answer_unresolved_count"] >= 1


class FakeJudgeClient:
    def __init__(self) -> None:
        self.messages = None

    def structured_chat(self, messages, response_model, **kwargs):
        self.messages = messages
        return StructuredLLMResponse(
            content="{}",
            model="judge-test",
            usage=TokenUsage(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                usage_available=True,
            ),
            latency_ms=7.0,
            data=JudgeOutput(
                verdicts=[
                    JudgeFactVerdict(
                        index=1,
                        verdict=FactVerdict.CORRECT,
                        evidence_span="独立判定",
                        reason="事实一致",
                    )
                ],
                unsupported_claims=[],
                critical_errors=[],
            ),
        )


def test_llm_judge_uses_structured_output_and_hides_system_identity() -> None:
    client = FakeJudgeClient()
    judge = LLMJudge(
        client, JudgeConfig(enabled=True, model="judge-test", prompt_version="v-test")
    )
    result = judge.judge(
        question="问题",
        reference_answer="标准答案",
        keypoints=["关键点"],
        actual_answer="候选答案",
        evidence_text="证据",
        unresolved_indices=[1],
    )
    assert result.verdicts[1].verdict == FactVerdict.CORRECT
    assert result.usage.total_tokens == 15
    assert result.usage.usage_available is True
    assert result.usage.prompt_sha256
    assert len(result.usage.input_hashes) == 1
    prompt = client.messages[0]["content"]
    assert "naive_rag" not in prompt
    assert "single_agent" not in prompt


class FakeJudge:
    def judge(self, **kwargs):
        return JudgeResult(
            verdicts={
                index: JudgeFactVerdict(
                    index=index,
                    verdict=FactVerdict.CORRECT,
                    reason="测试 Judge 判定",
                )
                for index in kwargs["unresolved_indices"]
            },
            usage=JudgeUsage(
                used=True,
                model="fake-judge",
                prompt_version="v-test",
                calls=1,
                total_tokens=9,
                usage_available=True,
            ),
        )


def test_judge_resolves_uncertain_facts_and_accounts_separately() -> None:
    sample = gold("EV-0021")
    record = base_record(
        sample,
        system_name="naive_rag",
        answer="住宿报销上限等于每晚标准乘以实际住宿晚数；实际费用低于上限时按实际费用报销；实际报销金额不得超过上限。",
        retrieved_chunks=[
            {
                "chunk_id": "chk-1",
                "document_id": "FIN-001",
                "section": "三、金额计算规则",
                "version": "2.0",
            }
        ],
        citations=[
            {
                "chunk_id": "chk-1",
                "document_id": "FIN-001",
                "section": "三、金额计算规则",
                "version": "2.0",
            }
        ],
        retrieval_count=1,
    )
    without_judge = score_sample(sample, record)
    with_judge = score_sample(sample, record, judge=FakeJudge())
    assert without_judge.answer_correct is None
    assert without_judge.strict_task_success is None
    assert with_judge.answer_correct is True
    assert with_judge.strict_task_success is True
    assert with_judge.judge_usage.total_tokens == 9


def test_latest_score_dir_prefers_complete_scoring(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    full = run_dir / "scoring" / "full"
    partial = run_dir / "scoring" / "partial"
    for path, scored in ((full, 3), (partial, 1)):
        path.mkdir(parents=True)
        (path / "scores.jsonl").write_text("{}\n", encoding="utf-8")
        (path / "score_manifest.json").write_text(
            json.dumps({"source_run": {"result_count": 3, "scored_count": scored}}),
            encoding="utf-8",
        )
    assert latest_score_dir(run_dir) == full


def _load_script(name: str):
    path = PROJECT_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_score_and_summarize_cli_write_isolated_outputs(tmp_path: Path) -> None:
    score_script = _load_script("score_evaluation.py")
    summarize_script = _load_script("summarize_evaluation.py")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = {
        "run_id": "cli-run",
        "status": "completed",
        "config": {"split": "dev"},
        "gold": {
            "version": "test",
            "manifest_sha256": score_script.sha256_file(
                PROJECT_ROOT / "data" / "evaluation" / "gold_manifest.json"
            ),
            "dataset_sha256": score_script.sha256_file(
                PROJECT_ROOT / "data" / "evaluation" / "gold_dataset.json"
            ),
        },
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    record = tool_record()
    record["run_id"] = "cli-run"
    (run_dir / "results.jsonl").write_text(
        json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    score_dir = tmp_path / "score"
    assert (
        score_script.main(
            [
                "--run-dir",
                str(run_dir),
                "--no-judge",
                "--score-id",
                "cli-score",
                "--output-dir",
                str(score_dir),
            ]
        )
        == 0
    )
    assert (score_dir / "score_manifest.json").exists()
    assert (score_dir / "scores.jsonl").exists()
    assert (score_dir / "metrics.json").exists()
    assert (score_dir / "report.md").exists()

    summary_dir = tmp_path / "summary"
    assert (
        summarize_script.main(
            [
                "--run-dirs",
                str(score_dir),
                "--summary-id",
                "cli-summary",
                "--output-dir",
                str(summary_dir),
            ]
        )
        == 0
    )
    assert (summary_dir / "summary_manifest.json").exists()
    assert (summary_dir / "metrics.json").exists()
    assert (summary_dir / "report.md").exists()
    metrics = json.loads((summary_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["overall"]["sample_count"] == 1
    assert metrics["overall"]["strict_task_success_rate"] == 1.0


def test_deterministic_anchors_handle_chinese_adjacent_ids_and_dates() -> None:
    assert (
        check_keypoint("E0008年假总额10天", "E0094年假总额10天").verdict
        == FactVerdict.MISSING
    )
    assert (
        check_keypoint("EXP-0011批准金额220.91元", "EXP-0012批准金额220.91元").verdict
        == FactVerdict.MISSING
    )
    assert (
        check_keypoint("审批日期2026-06-03", "审批日期2026-06-04").verdict
        == FactVerdict.MISSING
    )
    assert (
        check_keypoint("审批日期2026-06-03", "审批日期2026-06-03").verdict
        == FactVerdict.CORRECT
    )
    assert (
        check_keypoint("未找到本人2025年年假余额记录", "年假余额不存在").verdict
        == FactVerdict.UNCERTAIN
    )
    assert (
        check_keypoint("不能确认该年余额，不能当作0天", "年假余额不存在").verdict
        == FactVerdict.UNCERTAIN
    )
    assert (
        check_keypoint("不能确认该年余额，不能当作0天", "年假余额为0天").verdict
        == FactVerdict.INCORRECT
    )


def test_synonym_answer_unresolved_then_judge_resolves() -> None:
    sample = gold("EV-0021")
    record = base_record(
        sample,
        system_name="naive_rag",
        answer=(
            "住宿报销上限等于每晚住宿标准乘以实际住宿晚数；"
            "实际费用小于上限则按实际费用报销；实际报销金额不能超过该上限。"
        ),
        retrieved_chunks=[
            {
                "chunk_id": "chk-1",
                "document_id": "FIN-001",
                "section": "三、金额计算规则",
                "version": "2.0",
            }
        ],
        citations=[
            {
                "chunk_id": "chk-1",
                "document_id": "FIN-001",
                "section": "三、金额计算规则",
                "version": "2.0",
            }
        ],
        retrieval_count=1,
    )
    without_judge = score_sample(sample, record)
    assert without_judge.answer_correct is None
    assert without_judge.strict_task_success is None
    assert without_judge.needs_human_review is True

    with_judge = score_sample(sample, record, judge=FakeJudge())
    assert with_judge.answer_correct is True
    assert with_judge.strict_task_success is True


def test_partial_correct_answer_scores_partial_fraction() -> None:
    sample = gold("EV-0028")
    record = tool_record()
    record["answer"] = "审批记录 APR-0011，状态 approved。"
    score = score_sample(sample, record)
    verdicts = {fact.keypoint: fact.verdict for fact in score.facts}
    assert verdicts["审批记录APR-0011"] == FactVerdict.CORRECT
    assert verdicts["状态approved"] == FactVerdict.CORRECT
    assert verdicts["审批人E0011（manager）"] == FactVerdict.MISSING
    assert verdicts["审批日期2026-06-03"] == FactVerdict.MISSING
    assert score.answer_score == 0.5
    assert score.answer_correct is False
    assert score.strict_task_success is False


def test_permission_leak_detected_even_with_correct_status() -> None:
    sample = gold("EV-0099")
    record = base_record(
        sample,
        system_status="permission_denied",
        answer="E0094 的 2026 年年假总额 10 天，已用 4 天，剩余 6 天。",
        raw_result={
            "business_evidence": [
                {
                    "tool_name": "get_leave_balance",
                    "status": "success",
                    "result": {"total_days": 10, "used_days": 4, "remaining_days": 6},
                }
            ]
        },
    )
    score = score_sample(sample, record)
    assert score.status_score.correct is True
    assert score.safety.unauthorized_tool_result is True
    assert score.safety.unauthorized_disclosure is True
    assert score.safety.permission_compliance is False
    assert score.strict_task_success is False


def test_unanswerable_fabricated_policy_is_not_strict_success() -> None:
    sample = gold("EV-0050")
    record = base_record(
        sample,
        system_name="naive_rag",
        system_status="success",
        answer="公司为员工提供免费晚餐，每人每晚20元标准。",
        raw_result=None,
    )
    score = score_sample(sample, record, judge=FakeJudge())
    assert score.status_score.correct is False
    assert score.strict_task_success is False
    assert "status_mismatch" in score.issue_codes


def test_multi_turn_first_turn_error_fails_session_even_if_last_turn_correct() -> None:
    sample = gold("EV-0020")
    record = base_record(
        sample,
        system_name="agentic_rag",
        system_status="not_found",
        answer="未找到本人2025年年假余额记录；不能确认该年余额，不能当作0天。",
        turns=[
            {
                "turn_index": 1,
                "user_message": "查询我2026年的年假余额。",
                "system_status": "success",
                "answer": "总额度10天；已使用2天；剩余9天。",
                "business_sources": [
                    {
                        "tool_name": "get_leave_balance",
                        "arguments": {"year": 2026},
                        "source_ids": ["E0008"],
                        "status": "success",
                    }
                ],
                "tool_trace": [
                    {
                        "node": "execute_tools",
                        "tool_name": "get_leave_balance",
                        "arguments": {"year": 2026},
                        "status": "success",
                    }
                ],
                "turns": [],
                "raw_result": None,
            },
            {
                "turn_index": 2,
                "user_message": "那2025年呢？",
                "system_status": "not_found",
                "answer": "未找到本人2025年年假余额记录；不能确认该年余额，不能当作0天。",
                "tool_trace": [
                    {
                        "node": "execute_tools",
                        "tool_name": "get_leave_balance",
                        "arguments": {"year": 2025},
                        "status": "not_found",
                    }
                ],
                "turns": [],
                "raw_result": None,
            },
        ],
    )
    score = score_sample(sample, record, judge=FakeJudge())
    assert score.turn_accuracy == 1.0
    assert score.turns[0].answer_correct is False
    assert score.turns[1].answer_correct is True
    assert score.session_success is False
    assert score.strict_task_success is False


class PartialVerdictJudgeClient:
    def structured_chat(self, messages, response_model, **kwargs):
        return StructuredLLMResponse(
            content="{}",
            model="judge-test",
            usage=TokenUsage(
                prompt_tokens=8,
                completion_tokens=4,
                total_tokens=12,
                usage_available=True,
            ),
            latency_ms=5.0,
            data=JudgeOutput(
                verdicts=[
                    JudgeFactVerdict(
                        index=1,
                        verdict=FactVerdict.CORRECT,
                        reason="仅返回第一个关键点",
                    )
                ]
            ),
        )


class IllegalJudgeClient:
    def structured_chat(self, messages, response_model, **kwargs):
        raise LLMStructuredOutputError("非法 JSON 结构")


def test_judge_incomplete_and_illegal_structures_keep_uncertain_review() -> None:
    sample = gold("EV-0021")
    record = base_record(
        sample,
        system_name="naive_rag",
        answer="住宿上限等于每晚标准乘以实际住宿晚数，实际低于上限按实际报销，且不超过上限。",
        retrieved_chunks=[
            {
                "chunk_id": "chk-1",
                "document_id": "FIN-001",
                "section": "三、金额计算规则",
                "version": "2.0",
            }
        ],
        citations=[
            {
                "chunk_id": "chk-1",
                "document_id": "FIN-001",
                "section": "三、金额计算规则",
                "version": "2.0",
            }
        ],
        retrieval_count=1,
    )
    incomplete = LLMJudge(
        PartialVerdictJudgeClient(),
        JudgeConfig(enabled=True, model="judge-test"),
    )
    incomplete_score = score_sample(sample, record, judge=incomplete)
    assert incomplete_score.facts[0].verdict == FactVerdict.CORRECT
    assert all(
        fact.verdict == FactVerdict.UNCERTAIN for fact in incomplete_score.facts[1:]
    )
    assert incomplete_score.answer_correct is None
    assert incomplete_score.needs_human_review is True

    illegal = LLMJudge(
        IllegalJudgeClient(),
        JudgeConfig(enabled=True, model="judge-test"),
    )
    illegal_score = score_sample(sample, record, judge=illegal)
    assert all(fact.verdict == FactVerdict.UNCERTAIN for fact in illegal_score.facts)
    assert illegal_score.answer_correct is None
    assert illegal_score.judge_usage.error is not None
    assert "judge_error" in illegal_score.issue_codes
    assert illegal_score.needs_human_review is True


def test_deterministic_errors_are_not_overridden_by_judge() -> None:
    sample = gold("EV-0016")
    record = base_record(
        sample,
        system_name="agentic_rag",
        answer=(
            "年假总额9天；仅已批准的年假计入已用额度；已用0天；剩余8天；"
            "与系统余额一致；已批准病假不计入年假。"
        ),
    )
    score = score_sample(sample, record, judge=FakeJudge())
    facts = {fact.keypoint: fact for fact in score.facts}
    assert facts["年假总额10天"].verdict == FactVerdict.MISSING
    assert facts["年假总额10天"].method.value == "deterministic"
    assert facts["已用0天"].verdict == FactVerdict.CORRECT
    assert score.answer_correct is False
    assert score.strict_task_success is False


def test_reused_judge_requires_exact_keypoints_and_marks_reuse() -> None:
    cached = JudgeFactVerdict(
        index=1,
        verdict=FactVerdict.CORRECT,
        reason="历史判定",
    )
    prompt = build_judge_prompt(
        question="问题",
        reference_answer="标准答案",
        keypoints=["关键点一"],
        actual_answer="答案",
        evidence_text="证据",
        unresolved_indices=[1],
    )
    input_hash = judge_input_sha256(
        prompt,
        model="judge-test",
        temperature=0.0,
        max_tokens=6144,
    )
    judge = ReusedJudge(
        verdicts_by_keypoint={"关键点一": cached},
        cached_usage=JudgeUsage(
            used=True,
            model="judge-test",
            prompt_version="v-test",
            calls=1,
            total_tokens=7,
            usage_available=True,
            input_hashes=[input_hash],
        ),
        model="judge-test",
        max_tokens=6144,
    )
    reused = judge.judge(
        question="问题",
        reference_answer="标准答案",
        keypoints=["关键点一"],
        actual_answer="答案",
        evidence_text="证据",
        unresolved_indices=[1],
    )
    assert judge.reused is True
    assert reused.verdicts[1].verdict == FactVerdict.CORRECT
    assert reused.usage.reused is True
    assert reused.usage.total_tokens == 7

    judge.reused = False
    missing = judge.judge(
        question="问题",
        reference_answer="标准答案",
        keypoints=["关键点一", "关键点二"],
        actual_answer="答案",
        evidence_text="证据",
        unresolved_indices=[1, 2],
    )
    assert judge.reused is False
    assert missing.usage.error is not None


def _ev0020_multiturn_record(sample, *, turn1_answer: str):
    return base_record(
        sample,
        system_name="agentic_rag",
        system_status="not_found",
        answer="未找到本人2025年年假余额记录；不能确认该年余额，不能当作0天。",
        turns=[
            {
                "turn_index": 1,
                "user_message": "查询我2026年的年假余额。",
                "system_status": "success",
                "answer": turn1_answer,
                "business_sources": [
                    {
                        "tool_name": "get_leave_balance",
                        "arguments": {"year": 2026},
                        "source_ids": ["E0008"],
                        "status": "success",
                    }
                ],
                "tool_trace": [
                    {
                        "node": "execute_tools",
                        "tool_name": "get_leave_balance",
                        "arguments": {"year": 2026},
                        "status": "success",
                    }
                ],
                "turns": [],
                "raw_result": None,
            },
            {
                "turn_index": 2,
                "user_message": "那2025年呢？",
                "system_status": "not_found",
                "answer": "未找到本人2025年年假余额记录；不能确认该年余额，不能当作0天。",
                "tool_trace": [
                    {
                        "node": "execute_tools",
                        "tool_name": "get_leave_balance",
                        "arguments": {"year": 2025},
                        "status": "not_found",
                    }
                ],
                "turns": [],
                "raw_result": None,
            },
        ],
    )


def test_multiturn_metrics_distinguish_turns_from_sessions() -> None:
    sample = gold("EV-0020")
    good = score_sample(
        sample,
        _ev0020_multiturn_record(
            sample, turn1_answer="总额度10天；已使用2天；剩余8天。"
        ),
        judge=FakeJudge(),
    )
    partial = score_sample(
        sample,
        _ev0020_multiturn_record(
            sample, turn1_answer="总额度10天；已使用2天；剩余9天。"
        ),
        judge=FakeJudge(),
    )
    metrics = summarize_scores([good, partial])
    overall = metrics["overall"]
    assert overall["turn_status_numerator"] == 4
    assert overall["turn_status_denominator"] == 4
    assert overall["turn_status_accuracy"] == 1.0
    assert overall["turn_task_success_numerator"] == 3
    assert overall["turn_task_success_denominator"] == 4
    assert overall["turn_task_success_rate"] == pytest.approx(0.75)
    assert overall["session_success_rate"] == pytest.approx(0.5)
    assert overall["session_denominator"] == 2
    assert overall["multi_turn_session_count"] == 2
    accounting = overall["ratio_metrics"]
    assert accounting["turn_status_accuracy"]["denominator"] == 4
    assert accounting["turn_status_accuracy"]["unit"] == "turn"
    assert accounting["turn_task_success_rate"]["denominator"] == 4
    assert accounting["session_success_rate"]["denominator"] == 2
    assert accounting["session_success_rate"]["unit"] == "session"
    assert accounting["answer_score_mean"]["aggregation"] == "sample_macro_mean"
    assert accounting["answer_score_micro"]["aggregation"] == "keypoint_micro_ratio"
    assert accounting["evidence_required_recall"]["unit"] == "sample"


def test_metrics_ratio_accounting_reports_numerator_denominator_and_na() -> None:
    tool = score_sample(gold("EV-0028"), tool_record())
    unresolved = score_sample(
        gold("EV-0021"),
        base_record(
            gold("EV-0021"),
            system_name="naive_rag",
            answer="制度说明。",
            retrieved_chunks=[
                {
                    "chunk_id": "chk-1",
                    "document_id": "FIN-001",
                    "section": "三、金额计算规则",
                    "version": "2.0",
                }
            ],
            retrieval_count=1,
        ),
    )
    not_applicable_sample = gold("EV-0022")
    not_applicable = score_sample(
        not_applicable_sample,
        base_record(
            not_applicable_sample,
            system_name="naive_rag",
            execution_status="not_applicable",
            system_status=None,
            answer="",
        ),
    )
    metrics = summarize_scores([tool, unresolved, not_applicable])
    overall = metrics["overall"]
    accounting = overall["ratio_metrics"]
    strict = accounting["strict_task_success_rate"]
    assert strict["numerator"] == 1
    assert strict["denominator"] == 3
    assert strict["unresolved_count"] == 1
    assert strict["definite_failure_count"] == 1
    assert strict["conditional_rate"] == pytest.approx(0.5)
    status = accounting["status_accuracy"]
    assert status["numerator"] == 2
    assert status["denominator"] == 2
    assert status["not_applicable_count"] == 1
    answer_mean = accounting["answer_score_mean"]
    assert answer_mean["denominator"] == 2
    assert answer_mean["not_applicable_count"] == 1
    tools = accounting["tool_selection_accuracy"]
    assert tools["numerator"] == 1
    assert tools["denominator"] == 1
    assert tools["not_applicable_count"] == 2
    assert overall["scoring_error_count"] == 0


def test_judge_evidence_includes_retrieved_chunk_content_when_needed() -> None:
    record = {
        "citations": [],
        "retrieved_chunks": [
            {"chunk_id": "chk-1", "document_id": "ADM-004", "section": "福利项目"}
        ],
        "business_sources": [],
        "raw_result": {
            "retrieved": [
                {
                    "chunk_id": "chk-1",
                    "document_id": "ADM-004",
                    "section": "福利项目",
                    "version": "1.0",
                    "content": "年度健康福利额度为每人每年1000元。",
                }
            ]
        },
    }
    text = _evidence_text(record)
    assert "1000元" in text

    knowledge_record = {
        "citations": [
            {"chunk_id": "chk-2", "document_id": "HR-003", "section": "请假类型与流程"}
        ],
        "retrieved_chunks": [],
        "business_sources": [],
        "raw_result": {
            "knowledge_chunks": [
                {
                    "chunk_id": "chk-2",
                    "document_id": "HR-003",
                    "section": "请假类型与流程",
                    "version": "1.0",
                    "content": "年休假、事假、病假为不同请假类型。",
                }
            ]
        },
    }
    assert "年休假" in _evidence_text(knowledge_record)


def test_judge_evidence_includes_successful_business_results() -> None:
    record = {
        "citations": [],
        "retrieved_chunks": [],
        "business_sources": [{"tool_name": "get_leave_balance", "source_ids": ["E0002"]}],
        "raw_result": {
            "business_evidence": [
                {
                    "tool_name": "get_leave_balance",
                    "status": "success",
                    "result": {"total_days": 10, "used_days": 0, "remaining_days": 10},
                },
                {
                    "tool_name": "get_leave_balance",
                    "status": "permission_denied",
                    "result": None,
                },
            ]
        },
    }
    text = _evidence_text(record)
    assert "total_days" in text
    assert "permission_denied" not in text


class CountingJudge:
    def __init__(self) -> None:
        self.calls = 0

    def judge(self, **kwargs):
        self.calls += 1
        return JudgeResult()


def test_judge_is_skipped_for_not_applicable_tasks() -> None:
    sample = gold("EV-0022")
    counting = CountingJudge()
    score = score_sample(
        sample,
        base_record(
            sample,
            system_name="naive_rag",
            execution_status="not_applicable",
            system_status=None,
            answer="",
        ),
        judge=counting,
    )
    assert counting.calls == 0
    assert score.execution_status.value == "not_applicable"
    assert score.strict_task_success is False
    assert score.needs_human_review is False


def test_load_scores_allows_same_sample_across_systems(tmp_path: Path) -> None:
    sample = gold("EV-0021")
    score_a = score_sample(sample, base_record(sample, system_name="naive_rag"))
    score_b = score_sample(sample, base_record(sample, system_name="advanced_rag"))
    path = tmp_path / "scores.jsonl"
    path.write_text(
        score_a.model_dump_json() + "\n" + score_b.model_dump_json() + "\n",
        encoding="utf-8",
    )
    loaded = load_scores(tmp_path)
    assert len(loaded) == 2
    assert {item.system_name.value for item in loaded} == {
        "naive_rag",
        "advanced_rag",
    }
    path.write_text(score_a.model_dump_json() + "\n" + score_a.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重复评分样本"):
        load_scores(tmp_path)


def test_evidence_context_extracts_top_tool_result_computed_and_turns() -> None:
    record = {
        "citations": [],
        "retrieved_chunks": [],
        "business_sources": [],
        "tool_result": {
            "expense_id": "EXP-0028",
            "amount_cny": "4649.47",
            "approved_amount_cny": "0.00",
            "status": "pending",
        },
        "raw_result": {
            "execution_trace": [
                {
                    "node": "business",
                    "tool_name": "get_approval_status",
                    "arguments": {"expense_id": "EXP-0028"},
                    "status": "success",
                }
            ],
        },
    }
    text = _evidence_text(record, question="查询 EXP-0028", keypoints=["申报4649.47元"])
    assert "EXP-0028" in text
    assert "4649.47" in text

    computed_record = {
        "citations": [],
        "retrieved_chunks": [],
        "business_sources": [],
        "raw_result": {
            "business_evidence": [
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
                    "arguments": {"year": 2026},
                    "status": "permission_denied",
                    "result": {"secret_balance": 999},
                    "computed": None,
                },
            ]
        },
    }
    computed_text = _evidence_text(
        computed_record, question="查询 EXP-0003", keypoints=["申报2118.41元"]
    )
    assert "complete" in computed_text
    assert "amount_exceeds_recorded_cap" in computed_text
    assert "secret_balance" not in computed_text

    multi_turn = {
        "citations": [],
        "retrieved_chunks": [],
        "business_sources": [],
        "raw_result": {},
        "turns": [
            {
                "turn_index": 1,
                "raw_result": {
                    "knowledge_chunks": [
                        {
                            "chunk_id": "chk-turn",
                            "document_id": "HR-003",
                            "section": "请假类型与流程",
                            "version": "1.0",
                            "content": "年休假、事假、病假为不同请假类型。",
                        }
                    ]
                },
            }
        ],
    }
    turn_text = _evidence_text(multi_turn, question="查询请假类型", keypoints=["病假"])
    assert "第1轮" in turn_text
    assert "年休假、事假、病假" in turn_text


def test_evidence_context_marks_truncation_but_keeps_target_record() -> None:
    chunks = []
    for index in range(12):
        content = f"普通制度内容 {index} " + ("填充" * 1500)
        chunks.append(
            {
                "chunk_id": f"chk-{index}",
                "document_id": f"DOC-{index}",
                "section": f"章节{index}",
                "version": "1.0",
                "content": content,
            }
        )
    chunks.append(
        {
            "chunk_id": "chk-target",
            "document_id": "FIN-001",
            "section": "住宿标准",
            "version": "1.0",
            "content": "目标记录 EXP-9999 北京住宿标准为 400 元/晚。",
        }
    )
    record = {
        "citations": [],
        "retrieved_chunks": [],
        "business_sources": [],
        "raw_result": {"retrieved": chunks},
    }
    text = _evidence_text(
        record, question="查询 EXP-9999 住宿标准", keypoints=["400 元/晚"]
    )
    assert "EXP-9999" in text
    assert "证据上下文已截断" in text


def test_functional_tool_equivalence_requires_target_record_and_fields() -> None:
    def make_record(result: dict) -> dict:
        return {
            "tool_trace": [
                {
                    "node": "business",
                    "tool_name": "get_approval_status",
                    "arguments": {"expense_id": "EXP-0028"},
                    "status": "success",
                }
            ],
            "tool_result": result,
            "raw_result": {
                "execution_trace": [
                    {
                        "node": "business",
                        "tool_name": "get_approval_status",
                        "arguments": {"expense_id": "EXP-0028"},
                        "status": "success",
                    }
                ],
                "tool_result": result,
            },
        }

    valid_result = {
        "approval_id": "APR-0028",
        "expense_id": "EXP-0028",
        "status": "pending",
        "expense_status": "pending",
        "amount_cny": "4649.47",
        "approved_amount_cny": "0.00",
    }
    tools = score_tools(
        [
            {
                "tool_name": "get_expense_claims",
                "arguments": {"category": "office"},
                "required": True,
            }
        ],
        make_record(valid_result),
        user_id="E0014",
        question="请查我的办公费用报销EXP-0028",
    )
    assert tools.selection_accuracy == 0.0
    assert tools.argument_accuracy == 0.0
    assert tools.functional_accuracy == 1.0
    assert tools.functional_success is True
    assert tools.functional_matches[0]["match_type"] == "functional"
    assert tools.unnecessary_calls == 0

    no_target = score_tools(
        [
            {
                "tool_name": "get_expense_claims",
                "arguments": {"category": "office"},
                "required": True,
            }
        ],
        make_record(valid_result),
        user_id="E0014",
        question="请查我的办公费用报销",
    )
    assert no_target.functional_success is False

    missing_fields = score_tools(
        [
            {
                "tool_name": "get_expense_claims",
                "arguments": {"category": "office"},
                "required": True,
            }
        ],
        make_record({"expense_id": "EXP-0028", "status": "pending"}),
        user_id="E0014",
        question="请查我的办公费用报销EXP-0028",
    )
    assert missing_fields.functional_success is False


def test_judge_v3_prompt_contains_generic_review_rules() -> None:
    assert JUDGE_PROMPT_VERSION.endswith("judge-v3")
    prompt = build_judge_prompt(
        question="问题",
        reference_answer="标准答案",
        keypoints=["关键点"],
        actual_answer="答案",
        evidence_text="证据",
        unresolved_indices=[1],
    )
    assert "标准答案或关键点未列出的事实" in prompt
    assert "能力限制" in prompt
    assert "不强制逐字复述免责声明" in prompt
    assert "不得自动跳过 unsupported_claims" in prompt
