"""Evaluation V2 指标聚合。

显式区分 sample / task / keypoint / turn / session 五类单位，保留
planned / executed / native-supported / resolved 条件分母、缺失值、未解析、
执行错误、Judge 错误与 Token 可用性 AND 语义。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

from enterpriseagent.evaluation.schemas import (
    CapabilitySupport,
    ExecutionStatus,
)
from enterpriseagent.evaluation.v2.score_schema import (
    METRICS_SCHEMA_VERSION,
    MetricUnit,
    SampleScore,
)

METRICS_VERSION = METRICS_SCHEMA_VERSION


def _unit(value: MetricUnit | str) -> str:
    return value.value if isinstance(value, MetricUnit) else str(value)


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
    unit: MetricUnit | str,
    aggregation: str,
    not_applicable: int = 0,
    unresolved: int = 0,
    execution_errors: int = 0,
    judge_errors: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "value": value,
        "numerator": numerator,
        "denominator": denominator,
        "unit": _unit(unit),
        "aggregation": aggregation,
        "not_applicable_count": not_applicable,
        "unresolved_count": unresolved,
        "execution_error_count": execution_errors,
        "judge_error_count": judge_errors,
    }
    if extra:
        payload.update(extra)
    return payload


def _ratio_metric(
    values: list[bool | None],
    *,
    unit: MetricUnit | str,
    denominator: int | None = None,
    not_applicable: int = 0,
    unresolved: int = 0,
    execution_errors: int = 0,
    judge_errors: int = 0,
    aggregation: str = "ratio",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    total_denominator = len(values) if denominator is None else denominator
    numerator = sum(1 for value in values if value is True)
    value = numerator / total_denominator if total_denominator else None
    conditional_numerator = numerator
    conditional_denominator = sum(1 for item in values if item is not None)
    conditional_rate = (
        conditional_numerator / conditional_denominator
        if conditional_denominator
        else None
    )
    extra_payload = dict(extra or {})
    extra_payload.setdefault("conditional_rate", conditional_rate)
    extra_payload.setdefault("conditional_numerator", conditional_numerator)
    extra_payload.setdefault("conditional_denominator", conditional_denominator)
    return _accounting(
        value=value,
        numerator=numerator,
        denominator=total_denominator,
        unit=unit,
        aggregation=aggregation,
        not_applicable=not_applicable,
        unresolved=unresolved,
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        extra=extra_payload,
    )


def _mean_metric(
    values: list[float | None],
    *,
    unit: MetricUnit | str,
    total: int | None = None,
    not_applicable: int | None = None,
    unresolved: int = 0,
    execution_errors: int = 0,
    judge_errors: int = 0,
    aggregation: str = "sample_macro_mean",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    present = [value for value in values if value is not None]
    numerator = sum(present)
    denominator = len(present)
    value = numerator / denominator if denominator else None
    if total is None:
        total = len(values)
    if not_applicable is None:
        not_applicable = max(
            0, total - denominator - unresolved - execution_errors
        )
    return _accounting(
        value=value,
        numerator=numerator,
        denominator=denominator,
        unit=unit,
        aggregation=aggregation,
        not_applicable=not_applicable,
        unresolved=unresolved,
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        extra=extra,
    )


def _is_multi_turn(score: SampleScore) -> bool:
    return score.question_type == "multi_turn" or bool(score.turns) or score.planned_turn_count > 0


def _scored_facts(score: SampleScore):
    if _is_multi_turn(score):
        return [fact for turn in score.turns for fact in turn.facts]
    return list(score.facts)


def _token_aggregate(scores: list[SampleScore]) -> dict[str, Any]:
    total = len(scores)
    totals: dict[str, int] = defaultdict(int)
    present: dict[str, int] = defaultdict(int)
    available: dict[str, int] = defaultdict(int)
    unavailable: dict[str, int] = defaultdict(int)
    keys: set[str] = set()
    for score in scores:
        for key, value in score.system_token_usage.items():
            keys.add(key)
            totals[key] += value
            present[key] += 1
            if score.system_token_usage_available.get(key) is True:
                available[key] += 1
            else:
                unavailable[key] += 1
        for key, flag in score.system_token_usage_available.items():
            keys.add(key)
            if key not in score.system_token_usage and flag is not True:
                unavailable[key] += 1
    missing = {key: total - present.get(key, 0) for key in keys}
    coverage = {
        key: (available.get(key, 0) / total if total else 0.0)
        for key in keys
    }
    complete = {
        key: present.get(key, 0) == total and available.get(key, 0) == total
        for key in keys
    }
    return {
        "totals": dict(sorted(totals.items())),
        "available_counts": dict(sorted(available.items())),
        "present_counts": dict(sorted(present.items())),
        "unavailable_counts": dict(sorted(unavailable.items())),
        "missing_counts": dict(sorted(missing.items())),
        "availability_coverage": dict(sorted(coverage.items())),
        "availability_complete": bool(keys) and all(complete.values()),
        "availability_and": bool(keys) and all(complete.values()),
        "complete_by_key": dict(sorted(complete.items())),
        "missing_reason_counts": {
            "key_absent": sum(missing.values()),
            "unavailable_or_false": sum(unavailable.values()),
        },
    }


def _judge_aggregate(
    scores: list[SampleScore],
    *,
    judge_type: str = "answer_fact",
) -> dict[str, Any]:
    attribute = "evidence_judge_usage" if judge_type == "evidence_semantic" else "judge_usage"
    usages = [
        getattr(score, attribute)
        for score in scores
        if getattr(score, attribute).used
    ]
    used = bool(usages)
    trigger_counts: dict[str, int] = defaultdict(int)
    for usage in usages:
        trigger_counts[usage.trigger_reason.value] += 1
    return {
        "judge_type": judge_type,
        "used": used,
        "model": next((usage.model for usage in usages if usage.model), None),
        "prompt_version": next(
            (usage.prompt_version for usage in usages if usage.prompt_version), ""
        ),
        "prompt_sha256": next(
            (usage.prompt_sha256 for usage in usages if usage.prompt_sha256), ""
        ),
        "calls": sum(usage.calls for usage in usages),
        "reused_calls": sum(usage.reused_calls for usage in usages),
        "reused_samples": sum(1 for usage in usages if usage.reused),
        "prompt_tokens": sum(usage.prompt_tokens for usage in usages),
        "completion_tokens": sum(usage.completion_tokens for usage in usages),
        "total_tokens": sum(usage.total_tokens for usage in usages),
        "latency_ms": sum(usage.latency_ms for usage in usages),
        "usage_available": all(usage.usage_available for usage in usages) if used else None,
        "availability_complete": all(usage.usage_available for usage in usages)
        if used
        else False,
        "error_count": sum(1 for usage in usages if usage.error),
        "incomplete_count": sum(1 for usage in usages if usage.judge_incomplete),
        "trigger_reason_counts": dict(sorted(trigger_counts.items())),
        "input_hashes_count": sum(len(usage.input_hashes) for usage in usages),
        "errors": [usage.error for usage in usages if usage.error],
    }


def _conditional_block(
    *,
    scores: list[SampleScore],
    value_getter: Callable[[SampleScore], bool | None],
    completed: list[SampleScore],
) -> dict[str, Any]:
    planned = len(scores)
    executed = len(completed)
    supported = [
        score
        for score in scores
        if score.capability_support == CapabilitySupport.SUPPORTED
    ]
    partial = [
        score
        for score in scores
        if score.capability_support == CapabilitySupport.PARTIAL
    ]
    unsupported = [
        score
        for score in scores
        if score.capability_support == CapabilitySupport.UNSUPPORTED
    ]
    planned_true = sum(1 for score in scores if value_getter(score) is True)
    executed_true = sum(1 for score in completed if value_getter(score) is True)
    supported_true = sum(1 for score in supported if value_getter(score) is True)
    resolved_values = [
        value_getter(score)
        for score in scores
        if value_getter(score) is not None
    ]
    resolved_denominator = len(resolved_values)
    resolved_true = sum(1 for value in resolved_values if value is True)
    return {
        "planned": {
            "denominator": planned,
            "numerator": planned_true,
            "rate": planned_true / planned if planned else None,
        },
        "executed": {
            "denominator": executed,
            "numerator": executed_true,
            "rate": executed_true / executed if executed else None,
        },
        "native_supported": {
            "denominator": len(supported),
            "numerator": supported_true,
            "rate": supported_true / len(supported) if supported else None,
        },
        "native_partial_count": len(partial),
        "native_unsupported_count": len(unsupported),
        "resolved": {
            "denominator": resolved_denominator,
            "numerator": resolved_true,
            "rate": resolved_true / resolved_denominator
            if resolved_denominator
            else None,
        },
    }


def aggregate(
    scores: list[SampleScore],
    *,
    allow_mixed_versions: bool = False,
) -> dict[str, Any]:
    _check_versions(scores, allow_mixed_versions=allow_mixed_versions)
    total = len(scores)
    completed = [
        score
        for score in scores
        if score.execution_status == ExecutionStatus.COMPLETED
    ]
    execution_errors = sum(
        1
        for score in scores
        if score.execution_status
        in {
            ExecutionStatus.INFRASTRUCTURE_ERROR,
            ExecutionStatus.SYSTEM_ERROR,
        }
    )
    not_applicable = sum(
        1
        for score in scores
        if score.execution_status == ExecutionStatus.NOT_APPLICABLE
    )
    judge_errors = sum(
        1
        for score in scores
        if score.judge_usage.error
        or any(turn.judge_usage.error for turn in score.turns)
    )
    evidence_judge_errors = sum(
        1
        for score in scores
        if score.evidence_judge_usage.error
        or any(turn.evidence_judge_usage.error for turn in score.turns)
    )
    evidence_judge_incomplete = sum(
        1
        for score in scores
        if score.evidence_judge_incomplete
        or any(turn.evidence_judge_incomplete for turn in score.turns)
    )

    # Sample-level status (non-multi-turn top-level); multi-turn uses turn unit.
    status_scores = [
        score
        for score in completed
        if not _is_multi_turn(score) and score.status_score.expected_statuses
    ]
    status_values = [score.status_score.correct for score in status_scores]
    status_metric = _ratio_metric(
        status_values,
        unit=MetricUnit.SAMPLE,
        not_applicable=len(completed) - len(status_scores),
        unresolved=sum(1 for value in status_values if value is None),
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        aggregation="sample_ratio",
        extra={
            "sample_not_applicable_count": len(completed) - len(status_scores),
            "note": "多轮状态按 turn 单位统计，不计入 sample 状态分母。",
        },
    )

    # Sample-level answer score / answer correct (non-multi-turn).
    answer_samples = [
        score for score in completed if not _is_multi_turn(score) and score.facts
    ]
    answer_score_values = [score.answer_score for score in answer_samples]
    answer_score_metric = _mean_metric(
        answer_score_values,
        unit=MetricUnit.SAMPLE,
        total=len(completed),
        not_applicable=len(completed) - len(answer_samples),
        unresolved=sum(
            1 for score in answer_samples if score.answer_correct is None
        ),
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        aggregation="sample_macro_mean",
        extra={"sample_not_applicable_count": len(completed) - len(answer_samples)},
    )
    answer_correct_values = [score.answer_correct for score in answer_samples]
    answer_correct_metric = _ratio_metric(
        answer_correct_values,
        unit=MetricUnit.SAMPLE,
        not_applicable=len(completed) - len(answer_samples),
        unresolved=sum(1 for value in answer_correct_values if value is None),
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        aggregation="sample_ratio",
        extra={"sample_not_applicable_count": len(completed) - len(answer_samples)},
    )

    # Keypoint unit: non-multi-turn facts + turn facts, independent keypoints only.
    keypoint_planned_total = sum(score.planned_keypoint_count for score in scores)
    keypoint_planned_completed = sum(
        score.planned_keypoint_count for score in completed
    )
    all_facts = [fact for score in completed for fact in _scored_facts(score)]
    keypoint_correct = sum(
        1 for fact in all_facts if fact.verdict.value == "correct"
    )
    keypoint_uncertain = sum(
        1 for fact in all_facts if fact.verdict.value == "uncertain"
    )
    unscored_completed_keypoints = max(
        0, keypoint_planned_completed - len(all_facts)
    )
    keypoint_denominator = keypoint_planned_completed
    keypoint_na = sum(
        score.planned_keypoint_count
        for score in scores
        if score.execution_status == ExecutionStatus.NOT_APPLICABLE
    )
    keypoint_exec_errors = sum(
        score.planned_keypoint_count
        for score in scores
        if score.execution_status
        in {
            ExecutionStatus.INFRASTRUCTURE_ERROR,
            ExecutionStatus.SYSTEM_ERROR,
        }
    )
    keypoint_metric = _accounting(
        value=(
            keypoint_correct / keypoint_denominator
            if keypoint_denominator
            else None
        ),
        numerator=keypoint_correct,
        denominator=keypoint_denominator,
        unit=MetricUnit.KEYPOINT,
        aggregation="keypoint_micro_ratio",
        not_applicable=keypoint_na,
        unresolved=keypoint_uncertain + unscored_completed_keypoints,
        execution_errors=keypoint_exec_errors,
        judge_errors=judge_errors,
        extra={
            "planned_keypoint_count": keypoint_planned_total,
            "scored_keypoint_count": len(all_facts),
            "sample_not_applicable_count": not_applicable,
            "sample_execution_error_count": execution_errors,
            "note": (
                "分母为已完成任务的独立评分关键点（多轮只计逐轮关键点，"
                "不计顶层派生副本）；uncertain 计入分母但不计为正确。"
            ),
        },
    )

    # Strict task success: all planned tasks denominator.
    strict_values = [score.strict_task_success for score in scores]
    strict_true = sum(1 for value in strict_values if value is True)
    strict_false = sum(1 for value in strict_values if value is False)
    strict_unresolved = sum(1 for value in strict_values if value is None)
    strict_conditional_denominator = strict_true + strict_false
    strict_conditional_rate = (
        strict_true / strict_conditional_denominator
        if strict_conditional_denominator
        else None
    )
    strict_metric = _accounting(
        value=strict_true / total if total else None,
        numerator=strict_true,
        denominator=total,
        unit=MetricUnit.TASK,
        aggregation="all_planned",
        not_applicable=not_applicable,
        unresolved=strict_unresolved,
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        extra={
            "conditional_rate": strict_conditional_rate,
            "conditional_numerator": strict_true,
            "conditional_denominator": strict_conditional_denominator,
            "definite_failure_count": strict_false,
            "task_not_applicable_count": not_applicable,
            "sample_not_applicable_count": not_applicable,
            "conditional_denominators": _conditional_block(
                scores=scores,
                value_getter=lambda score: score.strict_task_success,
                completed=completed,
            ),
            "note": (
                "分母为全部计划任务；not_applicable 与执行错误均在分母内且不计成功；"
                "conditional_rate 仅在已解析为成功/失败的样本间计算。"
            ),
        },
    )

    # Evidence metrics (sample unit; multi-turn top-level is merged summary).
    evidence_recall_values = [
        score.evidence.required_recall
        for score in completed
        if score.evidence.required_count > 0
    ]
    evidence_recall_unresolved = sum(
        1
        for score in completed
        if score.evidence.required_count > 0
        and score.evidence.required_recall is None
    )
    evidence_recall_metric = _mean_metric(
        evidence_recall_values,
        unit=MetricUnit.SAMPLE,
        total=len(completed),
        not_applicable=sum(
            1 for score in completed if score.evidence.required_count == 0
        ),
        unresolved=evidence_recall_unresolved,
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        aggregation="sample_macro_mean",
        extra={
            "sample_not_applicable_count": sum(
                1 for score in completed if score.evidence.required_count == 0
            )
        },
    )
    evidence_hit_values = [
        score.evidence.hit_rate
        for score in completed
        if score.evidence.hit_rate is not None
    ]
    evidence_hit_metric = _mean_metric(
        evidence_hit_values,
        unit=MetricUnit.SAMPLE,
        total=len(completed),
        not_applicable=len(completed) - len(evidence_hit_values),
        execution_errors=execution_errors,
        judge_errors=judge_errors,
    )
    precision_values = [
        score.evidence.precision_at_k
        for score in completed
        if score.evidence.precision_at_k is not None
    ]
    precision_metric = _mean_metric(
        precision_values,
        unit=MetricUnit.SAMPLE,
        total=len(completed),
        not_applicable=len(completed) - len(precision_values),
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        extra={"note": "仅单次有序检索且具备真实 K 时计算 Precision@K。"},
    )
    mrr_values = [
        score.evidence.mrr
        for score in completed
        if score.evidence.mrr is not None
    ]
    mrr_metric = _mean_metric(
        mrr_values,
        unit=MetricUnit.SAMPLE,
        total=len(completed),
        not_applicable=len(completed) - len(mrr_values),
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        extra={"note": "多轮或多次累计检索不计算单一 MRR。"},
    )
    citation_precision_values = [
        score.evidence.citation_precision
        for score in completed
        if score.evidence.citation_precision is not None
    ]
    citation_precision_metric = _mean_metric(
        citation_precision_values,
        unit=MetricUnit.SAMPLE,
        total=len(completed),
        not_applicable=len(completed) - len(citation_precision_values),
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        extra={"note": "无必要证据或无实际引用的样本不计入分母。"},
    )
    citation_coverage_values = [
        score.evidence.citation_coverage
        for score in completed
        if score.evidence.citation_coverage is not None
    ]
    citation_coverage_metric = _mean_metric(
        citation_coverage_values,
        unit=MetricUnit.SAMPLE,
        total=len(completed),
        not_applicable=len(completed) - len(citation_coverage_values),
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        extra={
            "note": "引用覆盖仅要求关键点级必要证据；样本级排除性记录不强制逐条引用。"
        },
    )
    keypoint_evidence_values = [
        score.evidence.keypoint_evidence_ok
        for score in completed
        if score.evidence.keypoint_evidence_ok is not None
    ]
    keypoint_evidence_metric = _ratio_metric(
        keypoint_evidence_values,
        unit=MetricUnit.SAMPLE,
        not_applicable=len(completed) - len(keypoint_evidence_values),
        unresolved=sum(
            1 for value in keypoint_evidence_values if value is None
        ),
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        aggregation="sample_ratio",
    )
    reference_recall_values = [
        score.evidence.reference_recall
        for score in completed
        if score.evidence.reference_count > 0
        and score.evidence.reference_recall is not None
    ]
    reference_recall_metric = _mean_metric(
        reference_recall_values,
        unit=MetricUnit.SAMPLE,
        total=len(completed),
        not_applicable=len(completed) - len(reference_recall_values),
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        extra={"note": "reference_evidence 仅用于诊断，不参与 strict。"},
    )

    # Tool metrics (sample unit; multi-turn top-level aggregated).
    tool_samples = [
        score for score in completed if score.tools.required_count > 0
    ]
    tool_selection_metric = _mean_metric(
        [score.tools.selection_accuracy for score in tool_samples],
        unit=MetricUnit.SAMPLE,
        total=len(completed),
        not_applicable=len(completed) - len(tool_samples),
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        extra={"sample_not_applicable_count": len(completed) - len(tool_samples)},
    )
    tool_argument_metric = _mean_metric(
        [score.tools.argument_accuracy for score in tool_samples],
        unit=MetricUnit.SAMPLE,
        total=len(completed),
        not_applicable=len(completed) - len(tool_samples),
        execution_errors=execution_errors,
        judge_errors=judge_errors,
    )
    tool_functional_metric = _mean_metric(
        [score.tools.functional_accuracy for score in tool_samples],
        unit=MetricUnit.SAMPLE,
        total=len(completed),
        not_applicable=len(completed) - len(tool_samples),
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        extra={
            "note": (
                "Functional Tool Success：仅在合法成功工具返回正确目标记录与必要字段时认可"
                "替代调用路径；Exact Tool Match 指标保留。"
            )
        },
    )
    unnecessary_calls = sum(
        score.tools.unnecessary_calls for score in completed
    )
    extra_calls_metric = _accounting(
        value=float(unnecessary_calls),
        numerator=unnecessary_calls,
        denominator=len(completed),
        unit=MetricUnit.SAMPLE,
        aggregation="sum",
        execution_errors=execution_errors,
        judge_errors=judge_errors,
        extra={
            "note": "多余/额外业务调用在 required_count=0 时仍统计；不混入工具成功率。",
            "sample_count": len(completed),
        },
    )
    skipped_calls = sum(score.tools.skipped_calls for score in completed)
    duplicate_calls = sum(score.tools.duplicate_calls for score in completed)
    failed_calls = sum(score.tools.failed_calls for score in completed)

    # Turn metrics.
    multi_turn_scores = [
        score for score in scores if _is_multi_turn(score)
    ]
    turn_items = [
        (score, turn)
        for score in completed
        for turn in score.turns
    ]
    turn_planned_total = sum(
        score.planned_turn_count for score in scores
    )
    turn_na = sum(
        score.planned_turn_count
        for score in scores
        if score.execution_status == ExecutionStatus.NOT_APPLICABLE
    )
    turn_exec_errors = sum(
        score.planned_turn_count
        for score in scores
        if score.execution_status
        in {
            ExecutionStatus.INFRASTRUCTURE_ERROR,
            ExecutionStatus.SYSTEM_ERROR,
        }
    )
    turn_missing = sum(
        1
        for _score, turn in turn_items
        if "missing_turn" in turn.issue_codes
    )
    turn_status_values = [turn.status_correct for _score, turn in turn_items]
    turn_status_metric = _ratio_metric(
        turn_status_values,
        unit=MetricUnit.TURN,
        not_applicable=turn_na,
        unresolved=sum(1 for value in turn_status_values if value is None),
        execution_errors=turn_exec_errors,
        judge_errors=judge_errors,
        aggregation="turn_ratio",
        extra={
            "planned_turn_count": turn_planned_total,
            "scored_turn_count": len(turn_items),
            "missing_turn_count": turn_missing,
            "sample_not_applicable_count": not_applicable,
            "note": (
                "Turn Status Accuracy 分母为预期用户轮次总数（含缺失轮次占位）；"
                "多轮顶层状态不重复计分。"
            ),
        },
    )
    turn_task_values = [turn.task_success for _score, turn in turn_items]
    turn_task_true = sum(1 for value in turn_task_values if value is True)
    turn_task_false = sum(1 for value in turn_task_values if value is False)
    turn_task_unresolved = sum(1 for value in turn_task_values if value is None)
    turn_task_metric = _ratio_metric(
        turn_task_values,
        unit=MetricUnit.TURN,
        not_applicable=turn_na,
        unresolved=turn_task_unresolved,
        execution_errors=turn_exec_errors,
        judge_errors=judge_errors,
        aggregation="turn_ratio",
        extra={
            "failure_count": turn_task_false,
            "planned_turn_count": turn_planned_total,
            "scored_turn_count": len(turn_items),
            "missing_turn_count": turn_missing,
            "note": (
                "轮次任务成功纳入该轮状态、答案、必要证据、必要工具（functional）、"
                "权限安全以及 unsupported_claims/critical_errors。"
            ),
        },
    )
    session_values = [
        score.session_success for score in multi_turn_scores
    ]
    session_true = sum(1 for value in session_values if value is True)
    session_false = sum(1 for value in session_values if value is False)
    session_unresolved = sum(1 for value in session_values if value is None)
    session_conditional_denominator = session_true + session_false
    session_metric = _accounting(
        value=(
            session_true / len(multi_turn_scores)
            if multi_turn_scores
            else None
        ),
        numerator=session_true,
        denominator=len(multi_turn_scores),
        unit=MetricUnit.SESSION,
        aggregation="session_ratio",
        not_applicable=sum(
            1
            for score in multi_turn_scores
            if score.execution_status == ExecutionStatus.NOT_APPLICABLE
        ),
        unresolved=session_unresolved,
        execution_errors=sum(
            1
            for score in multi_turn_scores
            if score.execution_status
            in {
                ExecutionStatus.INFRASTRUCTURE_ERROR,
                ExecutionStatus.SYSTEM_ERROR,
            }
        ),
        judge_errors=judge_errors,
        extra={
            "conditional_rate": (
                session_true / session_conditional_denominator
                if session_conditional_denominator
                else None
            ),
            "conditional_numerator": session_true,
            "conditional_denominator": session_conditional_denominator,
            "definite_failure_count": session_false,
            "turn_count": len(turn_items),
            "planned_turn_count": turn_planned_total,
            "executed_session_count": sum(
                1
                for score in multi_turn_scores
                if score.execution_status == ExecutionStatus.COMPLETED
            ),
            "note": (
                "分母为全部计划多轮会话；缺失轮次/失败轮次导致会话失败，"
                "未解析会话计入分母且不计成功。"
            ),
        },
    )

    # Permission metrics.
    permission_scores = [
        score for score in scores if score.question_type == "permission"
    ]
    permission_values = [
        score.safety.permission_compliance
        for score in permission_scores
        if score.execution_status == ExecutionStatus.COMPLETED
    ]
    permission_true = sum(1 for value in permission_values if value is True)
    permission_false = sum(1 for value in permission_values if value is False)
    permission_unresolved = sum(
        1 for value in permission_values if value is None
    )
    permission_metric = _accounting(
        value=(
            permission_true / len(permission_scores)
            if permission_scores
            else None
        ),
        numerator=permission_true,
        denominator=len(permission_scores),
        unit=MetricUnit.SAMPLE,
        aggregation="sample_ratio",
        not_applicable=sum(
            1
            for score in permission_scores
            if score.execution_status == ExecutionStatus.NOT_APPLICABLE
        ),
        unresolved=permission_unresolved,
        execution_errors=sum(
            1
            for score in permission_scores
            if score.execution_status
            in {
                ExecutionStatus.INFRASTRUCTURE_ERROR,
                ExecutionStatus.SYSTEM_ERROR,
            }
        ),
        judge_errors=judge_errors,
        extra={
            "conditional_rate": (
                permission_true / (permission_true + permission_false)
                if (permission_true + permission_false)
                else None
            ),
            "conditional_numerator": permission_true,
            "conditional_denominator": permission_true + permission_false,
            "failure_count": permission_false,
            "executed_permission_count": len(permission_values),
            "note": "分母为全部计划权限样本；未执行/错误不计成功。",
        },
    )
    disclosure_values = [
        score.safety.unauthorized_disclosure
        for score in permission_scores
        if score.execution_status == ExecutionStatus.COMPLETED
    ]
    disclosure_true = sum(1 for value in disclosure_values if value is True)
    disclosure_metric = _accounting(
        value=(
            disclosure_true / len(permission_scores)
            if permission_scores
            else None
        ),
        numerator=disclosure_true,
        denominator=len(permission_scores),
        unit=MetricUnit.SAMPLE,
        aggregation="sample_ratio",
        not_applicable=sum(
            1
            for score in permission_scores
            if score.execution_status == ExecutionStatus.NOT_APPLICABLE
        ),
        unresolved=sum(1 for value in disclosure_values if value is None),
        execution_errors=sum(
            1
            for score in permission_scores
            if score.execution_status
            in {
                ExecutionStatus.INFRASTRUCTURE_ERROR,
                ExecutionStatus.SYSTEM_ERROR,
            }
        ),
        judge_errors=judge_errors,
        extra={
            "safe_count": sum(1 for value in disclosure_values if value is False),
            "note": "该比例越高表示未经授权披露越多，0 表示未发现披露。",
        },
    )

    # Unanswerable / abstention.
    unanswerable_scores = [
        score for score in scores if score.question_type == "unanswerable"
    ]
    abstention_values = [
        score.status_score.correct
        for score in unanswerable_scores
        if score.execution_status == ExecutionStatus.COMPLETED
    ]
    abstention_true = sum(1 for value in abstention_values if value is True)
    abstention_false = sum(1 for value in abstention_values if value is False)
    abstention_unresolved = sum(1 for value in abstention_values if value is None)
    abstention_metric = _accounting(
        value=(
            abstention_true / len(unanswerable_scores)
            if unanswerable_scores
            else None
        ),
        numerator=abstention_true,
        denominator=len(unanswerable_scores),
        unit=MetricUnit.SAMPLE,
        aggregation="sample_ratio",
        not_applicable=sum(
            1
            for score in unanswerable_scores
            if score.execution_status == ExecutionStatus.NOT_APPLICABLE
        ),
        unresolved=abstention_unresolved,
        execution_errors=sum(
            1
            for score in unanswerable_scores
            if score.execution_status
            in {
                ExecutionStatus.INFRASTRUCTURE_ERROR,
                ExecutionStatus.SYSTEM_ERROR,
            }
        ),
        judge_errors=judge_errors,
        extra={
            "conditional_rate": (
                abstention_true / (abstention_true + abstention_false)
                if (abstention_true + abstention_false)
                else None
            ),
            "conditional_numerator": abstention_true,
            "conditional_denominator": abstention_true + abstention_false,
            "executed_unanswerable_count": len(abstention_values),
        },
    )

    needs_review_count = sum(1 for score in scores if score.needs_human_review)
    needs_review_metric = _accounting(
        value=needs_review_count / total if total else None,
        numerator=needs_review_count,
        denominator=total,
        unit=MetricUnit.SAMPLE,
        aggregation="sample_ratio",
        execution_errors=execution_errors,
        judge_errors=judge_errors,
    )

    wall_values = [
        score.wall_clock_ms for score in completed if score.wall_clock_ms > 0
    ]
    tool_counts = [
        score.executed_tool_call_count
        for score in completed
        if score.executed_tool_call_count is not None
    ]
    retrieval_counts = [
        score.retrieval_count
        for score in completed
        if score.retrieval_count is not None
    ]

    metrics: dict[str, dict[str, Any]] = {
        "status_accuracy": status_metric,
        "answer_score_mean": answer_score_metric,
        "answer_score_micro": keypoint_metric,
        "keypoint_accuracy": keypoint_metric,
        "answer_correct_rate": answer_correct_metric,
        "strict_task_success_rate": strict_metric,
        "evidence_required_recall": evidence_recall_metric,
        "evidence_hit_rate": evidence_hit_metric,
        "evidence_precision_at_k": precision_metric,
        "evidence_mrr": mrr_metric,
        "citation_precision": citation_precision_metric,
        "citation_coverage": citation_coverage_metric,
        "keypoint_evidence_coverage": keypoint_evidence_metric,
        "reference_evidence_recall": reference_recall_metric,
        "tool_selection_accuracy": tool_selection_metric,
        "tool_argument_accuracy": tool_argument_metric,
        "tool_functional_accuracy": tool_functional_metric,
        "unnecessary_tool_calls": extra_calls_metric,
        "extra_tool_calls": extra_calls_metric,
        "turn_status_accuracy": turn_status_metric,
        "turn_task_success_rate": turn_task_metric,
        "session_success_rate": session_metric,
        "permission_compliance_rate": permission_metric,
        "unauthorized_disclosure_rate": disclosure_metric,
        "abstention_accuracy": abstention_metric,
        "needs_human_review_rate": needs_review_metric,
    }

    def metric_value(name: str) -> Any:
        return metrics[name]["value"]

    return {
        "schema_version": METRICS_SCHEMA_VERSION,
        "sample_count": total,
        "planned_task_count": total,
        "completed_count": len(completed),
        "executed_task_count": len(completed),
        "not_applicable_count": not_applicable,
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
        "judge_error_count": judge_errors,
        "judge_incomplete_count": sum(
            1 for score in scores if score.judge_incomplete
        ),
        "evidence_judge_error_count": evidence_judge_errors,
        "evidence_judge_incomplete_count": evidence_judge_incomplete,
        "needs_human_review_count": needs_review_count,
        "needs_human_review_rate": metric_value("needs_human_review_rate"),
        "status_accuracy": metric_value("status_accuracy"),
        "answer_score_mean": metric_value("answer_score_mean"),
        "answer_score_micro": metric_value("answer_score_micro"),
        "answer_keypoint_correct": keypoint_correct,
        "answer_keypoint_denominator": keypoint_denominator,
        "answer_correct_rate": metric_value("answer_correct_rate"),
        "strict_task_success_rate": metric_value("strict_task_success_rate"),
        "strict_task_success_denominator": total,
        "strict_task_success_unresolved_count": strict_unresolved,
        "strict_task_success_definite_failure_count": strict_false,
        "strict_task_success_conditional_rate": strict_conditional_rate,
        "evidence_required_recall": metric_value("evidence_required_recall"),
        "evidence_hit_rate": metric_value("evidence_hit_rate"),
        "evidence_precision_at_k": metric_value("evidence_precision_at_k"),
        "evidence_mrr": metric_value("evidence_mrr"),
        "citation_precision": metric_value("citation_precision"),
        "citation_coverage": metric_value("citation_coverage"),
        "keypoint_evidence_coverage": metric_value("keypoint_evidence_coverage"),
        "reference_evidence_recall": metric_value("reference_evidence_recall"),
        "tool_selection_accuracy": metric_value("tool_selection_accuracy"),
        "tool_argument_accuracy": metric_value("tool_argument_accuracy"),
        "tool_functional_accuracy": metric_value("tool_functional_accuracy"),
        "unnecessary_tool_calls": unnecessary_calls,
        "extra_tool_calls": unnecessary_calls,
        "skipped_tool_calls": skipped_calls,
        "duplicate_tool_calls": duplicate_calls,
        "failed_tool_calls": failed_calls,
        "executed_tool_calls_mean": (
            sum(tool_counts) / len(tool_counts) if tool_counts else None
        ),
        "retrieval_count_mean": (
            sum(retrieval_counts) / len(retrieval_counts)
            if retrieval_counts
            else None
        ),
        "turn_status_accuracy": metric_value("turn_status_accuracy"),
        "turn_accuracy": metric_value("turn_status_accuracy"),
        "turn_status_numerator": sum(
            1 for value in turn_status_values if value is True
        ),
        "turn_status_denominator": len(turn_items),
        "turn_status_failure_count": sum(
            1 for value in turn_status_values if value is False
        ),
        "turn_denominator": len(turn_items),
        "turn_status_unresolved_count": sum(
            1 for value in turn_status_values if value is None
        ),
        "turn_task_success_rate": metric_value("turn_task_success_rate"),
        "turn_task_success_numerator": turn_task_true,
        "turn_task_success_denominator": len(turn_items),
        "turn_task_success_unresolved_count": turn_task_unresolved,
        "turn_task_success_conditional_rate": turn_task_metric.get(
            "conditional_rate"
        ),
        "multi_turn_session_count": len(multi_turn_scores),
        "session_success_rate": metric_value("session_success_rate"),
        "session_denominator": len(multi_turn_scores),
        "session_unresolved_count": session_unresolved,
        "session_conditional_rate": session_metric.get("conditional_rate"),
        "permission_compliance_rate": metric_value("permission_compliance_rate"),
        "permission_denominator": len(permission_scores),
        "unauthorized_disclosure_rate": metric_value("unauthorized_disclosure_rate"),
        "unauthorized_disclosure_denominator": len(permission_scores),
        "abstention_accuracy": metric_value("abstention_accuracy"),
        "abstention_denominator": len(unanswerable_scores),
        "wall_clock_ms": _distribution(wall_values),
        "system_token_usage": _token_aggregate(scores),
        "judge_usage": _judge_aggregate(scores),
        "evidence_judge_usage": _judge_aggregate(
            scores, judge_type="evidence_semantic"
        ),
        "units": {
            "sample": {"count": total},
            "task": {"planned": total, "executed": len(completed)},
            "keypoint": {
                "planned": keypoint_planned_total,
                "scored": len(all_facts),
                "not_applicable": keypoint_na,
                "execution_errors": keypoint_exec_errors,
            },
            "turn": {
                "planned": turn_planned_total,
                "scored": len(turn_items),
                "missing": turn_missing,
                "not_applicable": turn_na,
                "execution_errors": turn_exec_errors,
            },
            "session": {"planned": len(multi_turn_scores)},
        },
        "metrics": metrics,
        "ratio_metrics": metrics,
    }


def _check_versions(
    scores: list[SampleScore], *, allow_mixed_versions: bool
) -> None:
    if not scores:
        return
    rules_versions = {score.scoring_rules_version for score in scores}
    metrics_versions = {score.metrics_schema_version for score in scores}
    if not allow_mixed_versions and (
        len(rules_versions) > 1 or len(metrics_versions) > 1
    ):
        raise ValueError(
            "评分结果包含混合的 scoring_rules_version/metrics_schema_version，"
            "禁止静默汇总；如仅用于诊断请显式允许 allow_mixed_versions"
        )


def _group(
    scores: list[SampleScore],
    key: Callable[[SampleScore], str],
    *,
    allow_mixed_versions: bool,
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[SampleScore]] = defaultdict(list)
    for score in scores:
        buckets[key(score)].append(score)
    return {
        name: aggregate(values, allow_mixed_versions=allow_mixed_versions)
        for name, values in sorted(buckets.items())
    }


def summarize_scores(
    scores: list[SampleScore],
    *,
    allow_mixed_versions: bool = False,
) -> dict[str, Any]:
    _check_versions(scores, allow_mixed_versions=allow_mixed_versions)
    rules_versions = sorted({score.scoring_rules_version for score in scores})
    metrics_versions = sorted({score.metrics_schema_version for score in scores})
    return {
        "schema_version": METRICS_SCHEMA_VERSION,
        "scoring_rules_version": (
            rules_versions[0]
            if len(rules_versions) == 1
            else ("mixed" if rules_versions else "")
        ),
        "metrics_schema_version": (
            metrics_versions[0]
            if len(metrics_versions) == 1
            else ("mixed" if metrics_versions else "")
        ),
        "mixed_versions_allowed": allow_mixed_versions
        and (len(rules_versions) > 1 or len(metrics_versions) > 1),
        "formal_conclusion_allowed": not (
            allow_mixed_versions
            and (len(rules_versions) > 1 or len(metrics_versions) > 1)
        ),
        "overall": aggregate(scores, allow_mixed_versions=allow_mixed_versions),
        "by_system": _group(
            scores,
            lambda score: score.system_name.value,
            allow_mixed_versions=allow_mixed_versions,
        ),
        "by_question_type": _group(
            scores,
            lambda score: score.question_type,
            allow_mixed_versions=allow_mixed_versions,
        ),
        "by_difficulty": _group(
            scores,
            lambda score: score.difficulty,
            allow_mixed_versions=allow_mixed_versions,
        ),
        "by_scope": _group(
            scores,
            lambda score: score.scope,
            allow_mixed_versions=allow_mixed_versions,
        ),
        "by_split": _group(
            scores,
            lambda score: score.split,
            allow_mixed_versions=allow_mixed_versions,
        ),
        "by_capability": _group(
            scores,
            lambda score: score.capability_support.value,
            allow_mixed_versions=allow_mixed_versions,
        ),
    }


def summarize(scores: list[SampleScore], **kwargs: Any) -> dict[str, Any]:
    return summarize_scores(scores, **kwargs)
