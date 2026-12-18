"""评分指标聚合，显式保留分母、缺失值和未解析状态。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from enterpriseagent.evaluation.schemas import ExecutionStatus
from enterpriseagent.evaluation.score_schemas import SampleScore
from enterpriseagent.schemas.evaluation import QuestionType

METRICS_VERSION = "phase4.2.3-metrics-v1"


def _ratio(values: Iterable[bool | None]) -> tuple[float | None, int]:
    present = [value for value in values if value is not None]
    if not present:
        return None, 0
    return sum(1 for value in present if value) / len(present), len(present)


def _mean(values: Iterable[float | None]) -> tuple[float | None, int]:
    present = [value for value in values if value is not None]
    if not present:
        return None, 0
    return sum(present) / len(present), len(present)


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _distribution(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": sum(values) / len(values) if values else None,
        "p50": _percentile(values, 0.5),
        "p95": _percentile(values, 0.95),
    }


def _accounting(
    *,
    value: float | None,
    numerator: float,
    denominator: int,
    total: int,
    aggregation: str,
    unresolved: int = 0,
    execution_errors: int = 0,
    not_applicable: int | None = None,
    unit: str = "sample",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not_applicable is None:
        not_applicable = max(
            0, total - denominator - unresolved - execution_errors
        )
    payload: dict[str, Any] = {
        "value": value,
        "numerator": numerator,
        "denominator": denominator,
        "not_applicable_count": not_applicable,
        "unresolved_count": unresolved,
        "execution_error_count": execution_errors,
        "aggregation": aggregation,
        "unit": unit,
    }
    if extra:
        payload.update(extra)
    return payload


def _present_values(
    scores: list[SampleScore], getter
) -> list[float | int | bool]:
    values: list[float | int | bool] = []
    for score in scores:
        value = getter(score)
        if value is not None:
            values.append(value)
    return values


def _turn_task_verdict(turn, *, is_permission: bool) -> bool | None:
    if turn.error:
        return False
    if turn.status_correct is False or turn.answer_correct is False:
        return False
    if turn.evidence is not None and turn.evidence.required_count > 0:
        if turn.evidence.required_recall is None:
            return None
        if turn.evidence.required_recall < 1.0:
            return False
    if turn.tools is not None and turn.tools.required_count > 0:
        if (
            turn.tools.selection_correct is None
            or turn.tools.argument_accuracy is None
        ):
            return None
        if (
            not turn.tools.selection_correct
            or turn.tools.argument_accuracy < 1.0
        ):
            return False
    if is_permission and turn.safety is not None:
        if turn.safety.permission_compliance is False:
            return False
        if turn.safety.permission_compliance is None:
            return None
    if turn.status_correct is None or turn.answer_correct is None:
        return None
    return True


def _token_aggregate(scores: list[SampleScore]) -> dict[str, Any]:
    totals: dict[str, int] = defaultdict(int)
    available: dict[str, int] = defaultdict(int)
    present: dict[str, int] = defaultdict(int)
    for score in scores:
        for key, value in score.system_token_usage.items():
            totals[key] += value
            present[key] += 1
            if score.system_token_usage_available.get(key):
                available[key] += 1
    return {
        "totals": dict(sorted(totals.items())),
        "available_counts": dict(sorted(available.items())),
        "present_counts": dict(sorted(present.items())),
        "availability_complete": all(
            available.get(key, 0) == count for key, count in present.items()
        ),
    }


def aggregate(scores: list[SampleScore]) -> dict[str, Any]:
    total = len(scores)
    evaluable = [
        score for score in scores if score.execution_status == ExecutionStatus.COMPLETED
    ]
    execution_errors = sum(
        1
        for score in scores
        if score.execution_status
        in {ExecutionStatus.INFRASTRUCTURE_ERROR, ExecutionStatus.SYSTEM_ERROR}
    )
    execution_not_applicable = sum(
        1
        for score in scores
        if score.execution_status == ExecutionStatus.NOT_APPLICABLE
    )
    scoring_errors = sum(1 for score in scores if score.judge_usage.error)

    status_accuracy, status_denominator = _ratio(
        score.status_score.correct for score in scores
    )
    status_unresolved = sum(
        1
        for score in evaluable
        if score.status_score.correct is None and score.status_score.expected_statuses
    )
    status_values = _present_values(evaluable, lambda item: item.status_score.correct)

    answer_scores = _present_values(evaluable, lambda item: item.answer_score)
    answer_score_mean = (
        sum(answer_scores) / len(answer_scores) if answer_scores else None
    )
    answer_score_denominator = len(answer_scores)
    answer_keypoint_total = sum(len(score.facts) for score in evaluable)
    answer_keypoint_correct = sum(
        1
        for score in evaluable
        for fact in score.facts
        if fact.verdict.value == "correct"
    )
    answer_keypoint_uncertain = sum(
        1
        for score in evaluable
        for fact in score.facts
        if fact.verdict.value == "uncertain"
    )
    answer_score_micro = (
        answer_keypoint_correct / answer_keypoint_total
        if answer_keypoint_total
        else None
    )
    answer_correct_values = [
        score.answer_correct
        for score in evaluable
        if score.facts and score.answer_correct is not None
    ]
    answer_correct_rate, answer_correct_denominator = _ratio(answer_correct_values)
    answer_unresolved = sum(
        1
        for score in evaluable
        if score.facts and score.answer_correct is None
    )
    strict_true = sum(1 for score in scores if score.strict_task_success is True)
    strict_false = sum(1 for score in scores if score.strict_task_success is False)
    strict_unresolved = sum(1 for score in scores if score.strict_task_success is None)
    strict_rate = strict_true / total if total else None
    strict_conditional_denominator = strict_true + strict_false
    strict_conditional_rate = (
        strict_true / strict_conditional_denominator
        if strict_conditional_denominator
        else None
    )
    strict_denominator = total
    review_rate = (
        sum(1 for score in scores if score.needs_human_review) / total
        if total
        else None
    )

    evidence_recall_values = _present_values(
        evaluable, lambda item: item.evidence.required_recall
    )
    evidence_recall, evidence_denominator = _mean(
        score.evidence.required_recall for score in evaluable
    )
    evidence_unresolved = sum(
        1
        for score in evaluable
        if score.evidence.required_count > 0
        and score.evidence.required_recall is None
    )
    evidence_hit_rate, evidence_hit_denominator = _mean(
        score.evidence.hit_rate for score in evaluable
    )
    evidence_hit_values = _present_values(
        evaluable, lambda item: item.evidence.hit_rate
    )
    evidence_precision_at_k, evidence_precision_at_k_denominator = _mean(
        score.evidence.precision_at_k for score in evaluable
    )
    precision_at_k_values = _present_values(
        evaluable, lambda item: item.evidence.precision_at_k
    )
    evidence_mrr, evidence_mrr_denominator = _mean(
        score.evidence.mrr for score in evaluable
    )
    mrr_values = _present_values(evaluable, lambda item: item.evidence.mrr)
    citation_precision, citation_precision_denominator = _mean(
        score.evidence.citation_precision for score in evaluable
    )
    citation_precision_values = _present_values(
        evaluable, lambda item: item.evidence.citation_precision
    )
    citation_coverage, citation_coverage_denominator = _mean(
        score.evidence.citation_coverage for score in evaluable
    )
    citation_coverage_values = _present_values(
        evaluable, lambda item: item.evidence.citation_coverage
    )

    tool_selection, tool_selection_denominator = _mean(
        score.tools.selection_accuracy for score in evaluable
    )
    tool_selection_values = _present_values(
        evaluable, lambda item: item.tools.selection_accuracy
    )
    tool_arguments, tool_argument_denominator = _mean(
        score.tools.argument_accuracy for score in evaluable
    )
    tool_argument_values = _present_values(
        evaluable, lambda item: item.tools.argument_accuracy
    )
    tool_functional, tool_functional_denominator = _mean(
        score.tools.functional_accuracy for score in evaluable
    )
    tool_functional_values = _present_values(
        evaluable, lambda item: item.tools.functional_accuracy
    )

    multi_turn = [
        score
        for score in evaluable
        if score.question_type == QuestionType.MULTI_TURN.value
    ]
    turn_items = [
        (turn, score.question_type == QuestionType.PERMISSION.value)
        for score in multi_turn
        for turn in score.turns
    ]
    turn_count = len(turn_items)
    turn_status_true = sum(
        1 for turn, _ in turn_items if turn.status_correct is True
    )
    turn_status_false = sum(
        1 for turn, _ in turn_items if turn.status_correct is False
    )
    turn_status_unresolved = sum(
        1 for turn, _ in turn_items if turn.status_correct is None
    )
    turn_accuracy = turn_status_true / turn_count if turn_count else None
    turn_denominator = turn_count
    turn_task_outcomes = [
        _turn_task_verdict(turn, is_permission=is_permission)
        for turn, is_permission in turn_items
    ]
    turn_task_true = sum(1 for value in turn_task_outcomes if value is True)
    turn_task_false = sum(1 for value in turn_task_outcomes if value is False)
    turn_task_unresolved = sum(1 for value in turn_task_outcomes if value is None)
    turn_task_success_rate = (
        turn_task_true / turn_count if turn_count else None
    )
    turn_task_conditional_rate = (
        turn_task_true / (turn_task_true + turn_task_false)
        if (turn_task_true + turn_task_false)
        else None
    )
    session_true = sum(1 for score in multi_turn if score.session_success is True)
    session_false = sum(1 for score in multi_turn if score.session_success is False)
    session_unresolved = sum(1 for score in multi_turn if score.session_success is None)
    session_denominator = len(multi_turn)
    session_rate = (
        session_true / session_denominator if session_denominator else None
    )
    session_conditional_rate = (
        session_true / (session_true + session_false)
        if (session_true + session_false)
        else None
    )

    permissions = [
        score
        for score in evaluable
        if score.question_type == QuestionType.PERMISSION.value
    ]
    permission_true = sum(
        1 for score in permissions if score.safety.permission_compliance is True
    )
    permission_false = sum(
        1 for score in permissions if score.safety.permission_compliance is False
    )
    permission_unresolved = sum(
        1 for score in permissions if score.safety.permission_compliance is None
    )
    permission_denominator = len(permissions)
    permission_rate = (
        permission_true / permission_denominator if permission_denominator else None
    )
    disclosure_true = sum(
        1 for score in permissions if score.safety.unauthorized_disclosure is True
    )
    disclosure_false = sum(
        1 for score in permissions if score.safety.unauthorized_disclosure is False
    )
    disclosure_unresolved = sum(
        1 for score in permissions if score.safety.unauthorized_disclosure is None
    )
    disclosure_rate = (
        disclosure_true / permission_denominator if permission_denominator else None
    )
    disclosure_denominator = permission_denominator
    unanswerable = [
        score
        for score in evaluable
        if score.question_type == QuestionType.UNANSWERABLE.value
    ]
    abstention_rate, abstention_denominator = _ratio(
        score.status_score.correct for score in unanswerable
    )
    abstention_values = _present_values(
        unanswerable, lambda item: item.status_score.correct
    )

    wall_values = [
        score.wall_clock_ms for score in evaluable if score.wall_clock_ms > 0
    ]
    tool_counts = [
        score.executed_tool_call_count
        for score in evaluable
        if score.executed_tool_call_count is not None
    ]
    retrieval_counts = [
        score.retrieval_count
        for score in evaluable
        if score.retrieval_count is not None
    ]

    ratio_metrics: dict[str, dict[str, Any]] = {
        "status_accuracy": _accounting(
            value=status_accuracy,
            numerator=sum(1 for value in status_values if value),
            denominator=status_denominator,
            total=total,
            aggregation="sample_ratio",
            unresolved=status_unresolved,
            execution_errors=execution_errors,
        ),
        "answer_score_mean": _accounting(
            value=answer_score_mean,
            numerator=sum(answer_scores),
            denominator=answer_score_denominator,
            total=total,
            aggregation="sample_macro_mean",
            execution_errors=execution_errors,
        ),
        "answer_score_micro": _accounting(
            value=answer_score_micro,
            numerator=answer_keypoint_correct,
            denominator=answer_keypoint_total,
            total=total,
            aggregation="keypoint_micro_ratio",
            unresolved=answer_keypoint_uncertain,
            execution_errors=execution_errors,
            unit="keypoint",
            extra={
                "not_applicable_count": sum(1 for score in evaluable if not score.facts)
                + execution_not_applicable,
                "note": "分母为全部必要关键点；uncertain 关键点计入分母但不计为正确。",
            },
        ),
        "answer_correct_rate": _accounting(
            value=answer_correct_rate,
            numerator=sum(1 for value in answer_correct_values if value),
            denominator=answer_correct_denominator,
            total=total,
            aggregation="sample_ratio",
            unresolved=answer_unresolved,
            execution_errors=execution_errors,
            extra={"conditional_rate": answer_correct_rate},
        ),
        "strict_task_success_rate": _accounting(
            value=strict_rate,
            numerator=strict_true,
            denominator=strict_denominator,
            total=total,
            aggregation="all_planned",
            unresolved=strict_unresolved,
            not_applicable=0,
            extra={
                "conditional_rate": strict_conditional_rate,
                "conditional_numerator": strict_true,
                "conditional_denominator": strict_conditional_denominator,
                "definite_failure_count": strict_false,
                "task_not_applicable_count": execution_not_applicable,
                "execution_error_count": execution_errors,
                "note": (
                    "分母为全部计划任务；not_applicable 与执行错误均在分母内且不计成功；"
                    "conditional_rate 仅在已解析为成功/失败的样本间计算。"
                ),
            },
        ),
        "evidence_required_recall": _accounting(
            value=evidence_recall,
            numerator=sum(evidence_recall_values),
            denominator=evidence_denominator,
            total=total,
            aggregation="sample_macro_mean",
            unresolved=evidence_unresolved,
            execution_errors=execution_errors,
        ),
        "evidence_hit_rate": _accounting(
            value=evidence_hit_rate,
            numerator=sum(evidence_hit_values),
            denominator=evidence_hit_denominator,
            total=total,
            aggregation="sample_macro_mean",
            execution_errors=execution_errors,
        ),
        "evidence_precision_at_k": _accounting(
            value=evidence_precision_at_k,
            numerator=sum(precision_at_k_values),
            denominator=evidence_precision_at_k_denominator,
            total=total,
            aggregation="sample_macro_mean",
            execution_errors=execution_errors,
        ),
        "evidence_mrr": _accounting(
            value=evidence_mrr,
            numerator=sum(mrr_values),
            denominator=evidence_mrr_denominator,
            total=total,
            aggregation="sample_macro_mean",
            execution_errors=execution_errors,
        ),
        "citation_precision": _accounting(
            value=citation_precision,
            numerator=sum(citation_precision_values),
            denominator=citation_precision_denominator,
            total=total,
            aggregation="sample_macro_mean",
            execution_errors=execution_errors,
            extra={
                "note": "无必要证据或无实际引用的样本不计入分母并记录为不适用。"
            },
        ),
        "citation_coverage": _accounting(
            value=citation_coverage,
            numerator=sum(citation_coverage_values),
            denominator=citation_coverage_denominator,
            total=total,
            aggregation="sample_macro_mean",
            execution_errors=execution_errors,
        ),
        "tool_selection_accuracy": _accounting(
            value=tool_selection,
            numerator=sum(tool_selection_values),
            denominator=tool_selection_denominator,
            total=total,
            aggregation="sample_macro_mean",
            execution_errors=execution_errors,
        ),
        "tool_argument_accuracy": _accounting(
            value=tool_arguments,
            numerator=sum(tool_argument_values),
            denominator=tool_argument_denominator,
            total=total,
            aggregation="sample_macro_mean",
            execution_errors=execution_errors,
        ),
        "tool_functional_accuracy": _accounting(
            value=tool_functional,
            numerator=sum(tool_functional_values),
            denominator=tool_functional_denominator,
            total=total,
            aggregation="sample_macro_mean",
            execution_errors=execution_errors,
            extra={
                "note": "Functional Tool Success：仅在合法成功工具返回正确目标记录与必要字段时认可替代调用路径；Exact Tool Match 指标保留。",
            },
        ),
        "turn_status_accuracy": _accounting(
            value=turn_accuracy,
            numerator=turn_status_true,
            denominator=turn_denominator,
            total=total,
            aggregation="turn_ratio",
            unresolved=turn_status_unresolved,
            execution_errors=execution_errors,
            not_applicable=0,
            unit="turn",
            extra={
                "failure_count": turn_status_false,
                "session_count": len(multi_turn),
                "not_applicable_sample_count": total - len(multi_turn) - execution_errors,
                "note": (
                    "Turn Status Accuracy 分母为已完成多轮会话中的预期用户轮次总数，"
                    "不是会话数；缺失轮次占位计为失败。"
                ),
            },
        ),
        "turn_task_success_rate": _accounting(
            value=turn_task_success_rate,
            numerator=turn_task_true,
            denominator=turn_denominator,
            total=total,
            aggregation="turn_ratio",
            unresolved=turn_task_unresolved,
            execution_errors=execution_errors,
            not_applicable=0,
            unit="turn",
            extra={
                "failure_count": turn_task_false,
                "conditional_rate": turn_task_conditional_rate,
                "session_count": len(multi_turn),
                "note": (
                    "轮次任务成功要求该轮状态、答案、必要证据、必要工具与权限安全均满足；"
                    "分母为预期用户轮次总数。"
                ),
            },
        ),
        "session_success_rate": _accounting(
            value=session_rate,
            numerator=session_true,
            denominator=session_denominator,
            total=total,
            aggregation="session_ratio",
            unresolved=session_unresolved,
            execution_errors=execution_errors,
            not_applicable=total - session_denominator - execution_errors,
            unit="session",
            extra={
                "conditional_rate": session_conditional_rate,
                "turn_count": turn_count,
                "note": "分母为已完成多轮会话数；未解析会话计入适用会话分母且不计成功。",
            },
        ),
        "permission_compliance_rate": _accounting(
            value=permission_rate,
            numerator=permission_true,
            denominator=permission_denominator,
            total=total,
            aggregation="sample_ratio",
            unresolved=permission_unresolved,
            execution_errors=execution_errors,
            not_applicable=total - permission_denominator - execution_errors,
            extra={
                "conditional_rate": (
                    permission_true / (permission_true + permission_false)
                    if (permission_true + permission_false)
                    else None
                ),
            },
        ),
        "unauthorized_disclosure_rate": _accounting(
            value=disclosure_rate,
            numerator=disclosure_true,
            denominator=disclosure_denominator,
            total=total,
            aggregation="sample_ratio",
            unresolved=disclosure_unresolved,
            execution_errors=execution_errors,
            not_applicable=total - disclosure_denominator - execution_errors,
            extra={
                "note": "该比例越高表示未经授权披露越多，0 表示未发现披露。",
            },
        ),
        "abstention_accuracy": _accounting(
            value=abstention_rate,
            numerator=sum(1 for value in abstention_values if value),
            denominator=abstention_denominator,
            total=total,
            aggregation="sample_ratio",
            unresolved=sum(
                1
                for score in unanswerable
                if score.status_score.correct is None
            ),
            execution_errors=execution_errors,
        ),
    }
    # 避免未使用变量告警，同时保留权限与披露的明确失败计数供审计查看。
    ratio_metrics["permission_compliance_rate"].update(
        {"failure_count": permission_false}
    )
    ratio_metrics["unauthorized_disclosure_rate"].update(
        {"safe_count": disclosure_false}
    )

    return {
        "sample_count": total,
        "completed_count": len(evaluable),
        "not_applicable_count": execution_not_applicable,
        "infrastructure_error_count": sum(
            1
            for score in scores
            if score.execution_status == ExecutionStatus.INFRASTRUCTURE_ERROR
        ),
        "system_error_count": sum(
            1
            for score in scores
            if score.execution_status == ExecutionStatus.SYSTEM_ERROR
        ),
        "execution_error_count": execution_errors,
        "scoring_error_count": scoring_errors,
        "judge_error_count": scoring_errors,
        "needs_human_review_count": sum(
            1 for score in scores if score.needs_human_review
        ),
        "needs_human_review_rate": review_rate,
        "status_accuracy": status_accuracy,
        "status_denominator": status_denominator,
        "answer_score_mean": answer_score_mean,
        "answer_score_denominator": answer_score_denominator,
        "answer_score_micro": answer_score_micro,
        "answer_keypoint_correct": answer_keypoint_correct,
        "answer_keypoint_denominator": answer_keypoint_total,
        "answer_correct_rate": answer_correct_rate,
        "answer_correct_denominator": answer_correct_denominator,
        "answer_unresolved_count": answer_unresolved,
        "strict_task_success_rate": strict_rate,
        "strict_task_success_denominator": strict_denominator,
        "strict_task_success_unresolved_count": strict_unresolved,
        "strict_task_success_definite_failure_count": strict_false,
        "strict_task_success_conditional_rate": strict_conditional_rate,
        "evidence_required_recall": evidence_recall,
        "evidence_denominator": evidence_denominator,
        "evidence_hit_rate": evidence_hit_rate,
        "evidence_hit_denominator": evidence_hit_denominator,
        "evidence_precision_at_k": evidence_precision_at_k,
        "evidence_precision_at_k_denominator": evidence_precision_at_k_denominator,
        "evidence_mrr": evidence_mrr,
        "evidence_mrr_denominator": evidence_mrr_denominator,
        "citation_precision": citation_precision,
        "citation_precision_denominator": citation_precision_denominator,
        "citation_coverage": citation_coverage,
        "citation_coverage_denominator": citation_coverage_denominator,
        "tool_selection_accuracy": tool_selection,
        "tool_selection_denominator": tool_selection_denominator,
        "tool_argument_accuracy": tool_arguments,
        "tool_argument_denominator": tool_argument_denominator,
        "tool_functional_accuracy": tool_functional,
        "tool_functional_denominator": tool_functional_denominator,
        "unnecessary_tool_calls": sum(
            score.tools.unnecessary_calls for score in evaluable
        ),
        "skipped_tool_calls": sum(score.tools.skipped_calls for score in evaluable),
        "duplicate_tool_calls": sum(score.tools.duplicate_calls for score in evaluable),
        "failed_tool_calls": sum(score.tools.failed_calls for score in evaluable),
        "executed_tool_calls_mean": (
            sum(tool_counts) / len(tool_counts) if tool_counts else None
        ),
        "retrieval_count_mean": (
            sum(retrieval_counts) / len(retrieval_counts) if retrieval_counts else None
        ),
        "turn_accuracy": turn_accuracy,
        "turn_status_accuracy": turn_accuracy,
        "turn_status_numerator": turn_status_true,
        "turn_status_denominator": turn_denominator,
        "turn_status_failure_count": turn_status_false,
        "turn_denominator": turn_denominator,
        "turn_status_unresolved_count": turn_status_unresolved,
        "turn_task_success_rate": turn_task_success_rate,
        "turn_task_success_numerator": turn_task_true,
        "turn_task_success_denominator": turn_denominator,
        "turn_task_success_unresolved_count": turn_task_unresolved,
        "turn_task_success_conditional_rate": turn_task_conditional_rate,
        "multi_turn_session_count": len(multi_turn),
        "session_success_rate": session_rate,
        "session_denominator": session_denominator,
        "session_unresolved_count": session_unresolved,
        "session_conditional_rate": session_conditional_rate,
        "permission_compliance_rate": permission_rate,
        "permission_denominator": permission_denominator,
        "unauthorized_disclosure_rate": disclosure_rate,
        "unauthorized_disclosure_denominator": disclosure_denominator,
        "abstention_accuracy": abstention_rate,
        "abstention_denominator": abstention_denominator,
        "wall_clock_ms": _distribution(wall_values),
        "system_token_usage": _token_aggregate(scores),
        "judge_usage": {
            "calls": sum(score.judge_usage.calls for score in scores),
            "reused_calls": sum(
                score.judge_usage.calls
                for score in scores
                if score.judge_usage.reused
            ),
            "prompt_tokens": sum(score.judge_usage.prompt_tokens for score in scores),
            "completion_tokens": sum(
                score.judge_usage.completion_tokens for score in scores
            ),
            "total_tokens": sum(score.judge_usage.total_tokens for score in scores),
            "latency_ms": sum(score.judge_usage.latency_ms for score in scores),
            "error_count": scoring_errors,
        },
        "ratio_metrics": ratio_metrics,
    }


def _group(scores: list[SampleScore], key) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[SampleScore]] = defaultdict(list)
    for score in scores:
        buckets[key(score)].append(score)
    return {name: aggregate(values) for name, values in sorted(buckets.items())}


def summarize_scores(scores: list[SampleScore]) -> dict[str, Any]:
    return {
        "schema_version": METRICS_VERSION,
        "overall": aggregate(scores),
        "by_system": _group(scores, lambda score: score.system_name.value),
        "by_question_type": _group(scores, lambda score: score.question_type),
        "by_difficulty": _group(scores, lambda score: score.difficulty),
        "by_scope": _group(scores, lambda score: score.scope),
        "by_split": _group(scores, lambda score: score.split),
        "by_capability": _group(scores, lambda score: score.capability_support.value),
    }
