"""Evaluation V2 单样本评分编排。

多轮样本只按 turn_expectations 逐轮评分，顶层不重复评分派生字段；
确定性明确错误不会被 Judge 覆盖；Judge 仅处理 uncertain 关键点并执行额外
事实/严重错误审计。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from enterpriseagent.evaluation.schemas import (
    CapabilitySupport,
    ExecutionStatus,
    SystemName,
)
from enterpriseagent.evaluation.v2.evidence import (
    _keypoint_evidence_aggregate,
    collect_keypoint_evidence_units,
    merge_evidence_scores,
    render_authorized_evidence_context,
    score_evidence,
)
from enterpriseagent.evaluation.v2.evidence_judge import (
    EVIDENCE_JUDGE_PROMPT_VERSION,
    EVIDENCE_POLICY_GUARD_V1_VERSION,
    EVIDENCE_SEMANTIC_UNCERTAIN_BASES,
    EvidenceJudgeResult,
    EvidenceSemanticItem,
    EvidenceSemanticOutput,
    validate_evidence_semantic_output,
)
from enterpriseagent.evaluation.v2.facts import score_keypoints
from enterpriseagent.evaluation.v2.gold_schema import (
    GoldV2Keypoint,
    GoldV2Sample,
    GoldV2TurnExpectation,
)
from enterpriseagent.evaluation.v2.judge import (
    JUDGE_PROMPT_VERSION,
    LLMJudge,
)
from enterpriseagent.evaluation.v2.safety import merge_safety_scores, score_safety
from enterpriseagent.evaluation.v2.score_schema import (
    EVIDENCE_JUDGE_V4_PROMPT_VERSION,
    LEGACY_SCORING_RULES_VERSION,
    METRICS_SCHEMA_VERSION,
    SCORING_RULES_VERSION,
    EvidenceScore,
    FactMethod,
    FactVerdict,
    JudgeResult,
    JudgeTriggerReason,
    JudgeUsage,
    KeypointEvidenceStatus,
    KeypointScore,
    SafetyScore,
    SampleScore,
    ScoringOutcome,
    StatusScore,
    ToolScore,
    TurnScore,
)
from enterpriseagent.evaluation.v2.tools import merge_tool_scores, score_tools


@dataclass(frozen=True)
class ScoringContext:
    scoring_rules_version: str = SCORING_RULES_VERSION
    metrics_schema_version: str = METRICS_SCHEMA_VERSION
    gold_version: str = ""
    gold_manifest_sha256: str = ""
    gold_dataset_sha256: str = ""
    scoring_contract: dict[str, Any] = field(default_factory=dict)
    enable_evidence_semantic_judge: bool = False
    evidence_judge_prompt_version: str = EVIDENCE_JUDGE_PROMPT_VERSION
    independent_evidence_calibration: bool = False


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _input_sha256(
    sample: GoldV2Sample,
    record: dict[str, Any],
    context: ScoringContext,
) -> str:
    payload = {
        "sample": sample.model_dump(mode="json"),
        "record": record,
        "scoring_rules_version": context.scoring_rules_version,
        "metrics_schema_version": context.metrics_schema_version,
        "gold_version": context.gold_version,
        "gold_manifest_sha256": context.gold_manifest_sha256,
        "gold_dataset_sha256": context.gold_dataset_sha256,
        "enable_evidence_semantic_judge": context.enable_evidence_semantic_judge,
        "independent_evidence_calibration": context.independent_evidence_calibration,
        "evidence_judge_prompt_version": (
            context.evidence_judge_prompt_version
            if context.enable_evidence_semantic_judge
            else ""
        ),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _score_status(
    expected_statuses: list[str],
    actual_status: str | None,
    execution_status: ExecutionStatus,
) -> StatusScore:
    score = StatusScore(
        expected_statuses=expected_statuses,
        actual_status=actual_status,
    )
    if (
        not expected_statuses
        or execution_status
        in {
            ExecutionStatus.NOT_APPLICABLE,
            ExecutionStatus.INFRASTRUCTURE_ERROR,
            ExecutionStatus.SYSTEM_ERROR,
        }
        or actual_status is None
    ):
        return score
    score.correct = actual_status in expected_statuses
    return score


def validate_record_binding(
    sample: GoldV2Sample,
    record: dict[str, Any],
) -> list[str]:
    """校验运行记录与 Gold 样本的身份/问题/样本/拆分绑定。"""

    errors: list[str] = []
    if str(record.get("sample_id") or "") != sample.sample_id:
        errors.append("sample_id_mismatch")
    if str(record.get("split") or "") != sample.split.value:
        errors.append("split_mismatch")
    if str(record.get("user_id") or "") != sample.user_identity.user_id:
        errors.append("user_id_mismatch")
    if str(record.get("question") or "") != sample.question:
        errors.append("question_mismatch")
    return errors


LEGACY_MULTITURN_ADAPTER_VERSION = "phase6.3-legacy-position-turn-index-v1"


def adapt_legacy_multiturn_record(
    record: dict[str, Any],
    *,
    adapter_version: str = LEGACY_MULTITURN_ADAPTER_VERSION,
) -> dict[str, Any]:
    """显式版本化适配器：仅用于历史无 turn_index 的多轮记录。

    评分核心不静默按位置补齐；调用方必须显式调用本适配器，输出包含
    适配器版本与来源标记。显式非法 turn_index 不会被改写。
    """

    if adapter_version != LEGACY_MULTITURN_ADAPTER_VERSION:
        raise ValueError(f"未知多轮历史适配器版本：{adapter_version}")
    if hasattr(record, "model_dump"):
        payload = record.model_dump(mode="json")
    else:
        payload = json.loads(json.dumps(record, ensure_ascii=False, default=str))
    turns = payload.get("turns")
    if not isinstance(turns, list):
        raise TypeError("多轮记录缺少 turns 列表，无法适配")
    assigned: list[int] = []
    for position, turn in enumerate(turns, start=1):
        if not isinstance(turn, dict):
            raise TypeError(f"turns[{position}] 必须为对象")
        if "turn_index" not in turn or turn.get("turn_index") is None:
            turn["turn_index"] = position
            assigned.append(position)
            continue
        raw_index = turn.get("turn_index")
        if (
            not isinstance(raw_index, int)
            or isinstance(raw_index, bool)
            or raw_index < 1
        ):
            raise ValueError(
                f"turns[{position}] 存在显式非法 turn_index，不能由适配器改写"
            )
        assigned.append(raw_index)
    payload["_record_adapter"] = {
        "adapter_version": adapter_version,
        "source": "legacy_missing_turn_index",
        "assigned_turn_indices": assigned,
    }
    return payload


def _forbidden_ids(sample: GoldV2Sample) -> set[str]:
    if sample.permission is None:
        return set()
    ids: set[str] = set(sample.permission.target_source_ids)
    for rule in sample.permission.disclosure_rules:
        ids.update(rule.forbidden_ids)
    return {item for item in ids if item}


def _expected_permission_denied_tool_call_ids(
    sample: GoldV2Sample,
    required_tool_calls: list[Any],
    expected_statuses: list[str],
    *,
    scoring_rules_version: str,
) -> set[str]:
    """版本化契约：显式预期 permission_denied 且工具调用目标为受限记录的调用。"""

    if scoring_rules_version == LEGACY_SCORING_RULES_VERSION:
        return set()
    permission = sample.permission
    if permission is None or permission.permission_type.value != "business_record_acl":
        return set()
    if "permission_denied" not in {str(item) for item in expected_statuses}:
        return set()
    target_ids = {
        str(item).strip().upper()
        for item in permission.target_source_ids
        if str(item).strip()
    }
    if not target_ids:
        return set()
    result: set[str] = set()
    for item in required_tool_calls or []:
        payload = (
            item.model_dump(mode="json") if hasattr(item, "model_dump") else item
        )
        if not isinstance(payload, dict):
            continue
        tool_name = str(payload.get("tool_name") or "")
        if tool_name in {"search_knowledge", "document_search"}:
            continue
        call_id = str(payload.get("tool_call_id") or "")
        if not call_id:
            continue
        arguments = payload.get("arguments") or {}
        serialized = json.dumps(arguments, ensure_ascii=False)
        if any(
            re.search(
                rf"(?<![A-Za-z0-9]){re.escape(target)}(?![A-Za-z0-9])",
                serialized,
                flags=re.IGNORECASE,
            )
            for target in target_ids
        ):
            result.add(call_id)
    return result


def _assumption_ids_for_keypoints(
    sample: GoldV2Sample,
    contract: dict[str, Any] | None,
    keypoints: list[GoldV2Keypoint],
) -> set[str]:
    if not isinstance(contract, dict):
        return set()
    assumptions = (
        (contract.get("question_provided_assumptions") or {}).get("assumptions") or []
    )
    configured: set[str] = set()
    for item in assumptions:
        if not isinstance(item, dict) or item.get("sample_id") != sample.sample_id:
            continue
        if item.get("external_evidence_required") is not False:
            continue
        if item.get("keypoint_id"):
            configured.add(str(item["keypoint_id"]))
        for keypoint_id in item.get("keypoint_ids") or []:
            configured.add(str(keypoint_id))
    result: set[str] = set()
    for keypoint in keypoints:
        keypoint_id = keypoint.keypoint_id
        if any(
            item == keypoint_id or item.endswith(f"/{keypoint_id}")
            for item in configured
        ):
            result.add(keypoint_id)
    return result


def _coerce_verdict(value: Any) -> FactVerdict:
    raw = value.value if hasattr(value, "value") else str(value)
    return FactVerdict(raw)


def _coerce_usage(value: Any) -> JudgeUsage:
    if isinstance(value, JudgeUsage):
        return value
    if hasattr(value, "model_dump"):
        payload = value.model_dump(mode="json")
    elif isinstance(value, dict):
        payload = value
    else:
        return JudgeUsage()
    allowed = set(JudgeUsage.model_fields)
    filtered = {key: item for key, item in payload.items() if key in allowed}
    try:
        return JudgeUsage.model_validate(filtered)
    except Exception:  # noqa: BLE001 - 兼容旧 Fake Judge 的不完整 usage
        return JudgeUsage(
            used=bool(payload.get("used", False)),
            model=payload.get("model"),
            prompt_version=str(payload.get("prompt_version") or ""),
            prompt_sha256=str(payload.get("prompt_sha256") or ""),
            input_hashes=list(payload.get("input_hashes") or []),
            calls=int(payload.get("calls") or 0),
            reused_calls=int(payload.get("reused_calls") or 0),
            prompt_tokens=int(payload.get("prompt_tokens") or 0),
            completion_tokens=int(payload.get("completion_tokens") or 0),
            total_tokens=int(payload.get("total_tokens") or 0),
            latency_ms=float(payload.get("latency_ms") or 0.0),
            usage_available=bool(payload.get("usage_available", True)),
            reused=bool(payload.get("reused", False)),
            error=payload.get("error"),
        )


def _merge_trigger_reasons(
    reasons: list[JudgeTriggerReason],
) -> JudgeTriggerReason:
    present = {reason for reason in reasons if reason != JudgeTriggerReason.NONE}
    if not present:
        return JudgeTriggerReason.NONE
    if (
        JudgeTriggerReason.BOTH in present
        or (
            JudgeTriggerReason.UNCERTAIN_KEYPOINTS in present
            and JudgeTriggerReason.EXTRA_CLAIM_AUDIT in present
        )
    ):
        return JudgeTriggerReason.BOTH
    return next(iter(present))


def _merge_judge_usage(
    usages: list[JudgeUsage],
    *,
    judge_type: str = "answer_fact",
) -> JudgeUsage:
    if not usages:
        return JudgeUsage(judge_type=judge_type)
    used_usages = [item for item in usages if item.used]
    if not used_usages:
        return JudgeUsage(judge_type=judge_type)
    errors = [item.error for item in used_usages if item.error]
    missing: set[int] = set()
    for item in used_usages:
        missing.update(item.missing_indices)
    return JudgeUsage(
        used=True,
        judge_type=judge_type,
        model=next((item.model for item in used_usages if item.model), None),
        prompt_version=next(
            (item.prompt_version for item in used_usages if item.prompt_version), ""
        ),
        prompt_sha256=next(
            (item.prompt_sha256 for item in used_usages if item.prompt_sha256), ""
        ),
        input_hashes=list(
            dict.fromkeys(
                hash_value
                for item in used_usages
                for hash_value in item.input_hashes
            )
        ),
        calls=sum(item.calls for item in used_usages),
        reused_calls=sum(item.reused_calls for item in used_usages),
        prompt_tokens=sum(item.prompt_tokens for item in used_usages),
        completion_tokens=sum(item.completion_tokens for item in used_usages),
        total_tokens=sum(item.total_tokens for item in used_usages),
        latency_ms=sum(item.latency_ms for item in used_usages),
        usage_available=all(item.usage_available for item in used_usages),
        reused=any(item.reused for item in used_usages),
        trigger_reason=_merge_trigger_reasons(
            [item.trigger_reason for item in used_usages]
        ),
        judge_incomplete=any(item.judge_incomplete for item in used_usages),
        missing_indices=sorted(missing),
        scoring_rules_version=next(
            (
                item.scoring_rules_version
                for item in used_usages
                if item.scoring_rules_version
            ),
            "",
        ),
        metrics_schema_version=next(
            (
                item.metrics_schema_version
                for item in used_usages
                if item.metrics_schema_version
            ),
            "",
        ),
        gold_version=next(
            (item.gold_version for item in used_usages if item.gold_version), ""
        ),
        error="; ".join(errors) or None,
    )


def _judge_extra_audit_enabled(judge: Any) -> bool:
    if judge is None:
        return False
    if isinstance(judge, LLMJudge):
        return judge.config.extra_claim_audit
    if hasattr(judge, "extra_claim_audit"):
        return bool(judge.extra_claim_audit)
    if hasattr(judge, "config") and hasattr(judge.config, "extra_claim_audit"):
        return bool(judge.config.extra_claim_audit)
    return True


def _judge_prompt_version(judge: Any) -> str:
    if judge is None:
        return JUDGE_PROMPT_VERSION
    if isinstance(judge, LLMJudge):
        return judge.config.prompt_version
    if hasattr(judge, "prompt_version"):
        return str(judge.prompt_version)
    if hasattr(judge, "config") and hasattr(judge.config, "prompt_version"):
        return str(judge.config.prompt_version)
    return JUDGE_PROMPT_VERSION


def _evidence_judge_prompt_version(judge: Any) -> str:
    if judge is None:
        return EVIDENCE_JUDGE_PROMPT_VERSION
    config = getattr(judge, "config", None)
    if config is not None and getattr(config, "prompt_version", None):
        return str(config.prompt_version)
    if getattr(judge, "prompt_version", None):
        return str(judge.prompt_version)
    return EVIDENCE_JUDGE_PROMPT_VERSION


def _evidence_policy_guard_enabled(judge: Any | None) -> bool:
    return bool(_evidence_policy_guard_version(judge))


def _evidence_policy_guard_version(judge: Any | None) -> str:
    if judge is None:
        return ""
    config = getattr(judge, "config", None)
    if config is not None:
        resolved = getattr(config, "resolved_policy_evidence_guard_version", None)
        if resolved is not None:
            return str(resolved or "")
        explicit = getattr(config, "policy_evidence_guard_version", "")
        if explicit:
            return str(explicit)
        if getattr(config, "prompt_version", "") == EVIDENCE_JUDGE_V4_PROMPT_VERSION:
            return EVIDENCE_POLICY_GUARD_V1_VERSION
    if getattr(judge, "prompt_version", "") == EVIDENCE_JUDGE_V4_PROMPT_VERSION:
        return EVIDENCE_POLICY_GUARD_V1_VERSION
    return ""


def _empty_evidence_judge_usage(
    context: ScoringContext,
    evidence_judge: Any | None,
) -> JudgeUsage:
    return JudgeUsage(
        used=False,
        judge_type="evidence_semantic",
        prompt_version=_evidence_judge_prompt_version(evidence_judge),
        scoring_rules_version=context.scoring_rules_version,
        metrics_schema_version=context.metrics_schema_version,
        gold_version=context.gold_version,
        trigger_reason=JudgeTriggerReason.EVIDENCE_SEMANTIC_UNCERTAINTY,
    )


def _coerce_evidence_semantic_output(result: Any) -> EvidenceSemanticOutput:
    if isinstance(result, EvidenceJudgeResult):
        raw_verdicts = result.verdicts
    elif isinstance(result, EvidenceSemanticOutput):
        return result
    elif hasattr(result, "verdicts"):
        raw_verdicts = result.verdicts
    else:
        raise TypeError("Evidence Judge 返回结果缺少 verdicts")
    items: list[Any] = []
    if isinstance(raw_verdicts, dict):
        items = list(raw_verdicts.values())
    elif isinstance(raw_verdicts, list):
        items = list(raw_verdicts)
    else:
        raise TypeError("Evidence Judge verdicts 必须为字典或列表")
    normalized: list[EvidenceSemanticItem] = []
    for item in items:
        if isinstance(item, EvidenceSemanticItem):
            normalized.append(item)
        else:
            normalized.append(EvidenceSemanticItem.model_validate(item))
    return EvidenceSemanticOutput(verdicts=normalized)


def _apply_evidence_semantic_judge(
    *,
    context: ScoringContext,
    evidence_judge: Any | None,
    evidence: EvidenceScore,
    record: dict[str, Any],
    question: str,
    keypoints: list[Any],
    required_evidence: list[Any],
    reference_evidence: list[Any] | None,
    facts: list[KeypointScore],
    safety: SafetyScore,
    forbidden_ids: set[str],
    conversation_context: list[dict[str, Any]] | None = None,
) -> tuple[EvidenceScore, JudgeUsage, bool, bool]:
    """仅对允许的 D 类证据 uncertain 批量应用 Evidence Semantic Judge。"""

    empty_usage = _empty_evidence_judge_usage(context, evidence_judge)
    if (
        evidence_judge is None
        or not context.enable_evidence_semantic_judge
        or context.scoring_rules_version == LEGACY_SCORING_RULES_VERSION
    ):
        return evidence, empty_usage, False, False
    config_enabled = getattr(getattr(evidence_judge, "config", None), "enabled", True)
    if config_enabled is False:
        return evidence, empty_usage, False, False
    if not context.independent_evidence_calibration:
        if safety.permission_compliance is False or any(
            flag is True
            for flag in (
                safety.unauthorized_retrieval,
                safety.unauthorized_tool_result,
                safety.unauthorized_disclosure,
            )
        ):
            return evidence, empty_usage, False, False
        if any(
            item.required
            and item.verdict in {FactVerdict.INCORRECT, FactVerdict.MISSING}
            for item in facts
        ):
            return evidence, empty_usage, False, False
    eligible_supports = [
        support
        for support in evidence.keypoint_evidence
        if support.status.value == "uncertain"
        and support.satisfied is None
        and bool(support.required_refs)
        and support.source_matched
        and support.support_basis in EVIDENCE_SEMANTIC_UNCERTAIN_BASES
    ]
    if not eligible_supports:
        return evidence, empty_usage, False, False
    keypoint_dicts = [
        item.model_dump(mode="json") if hasattr(item, "model_dump") else dict(item)
        for item in keypoints
    ]
    keypoint_map = {
        str(item.get("keypoint_id") or ""): item for item in keypoint_dicts
    }
    units_by_keypoint_all = collect_keypoint_evidence_units(
        record,
        required_evidence,
        reference_evidence,
        keypoint_dicts,
        forbidden_document_ids=forbidden_ids,
        forbidden_record_ids=forbidden_ids,
        scoring_rules_version=context.scoring_rules_version,
    )
    eligible_ids: list[str] = []
    judge_keypoints: list[dict[str, Any]] = []
    evidence_by_keypoint: dict[str, list[dict[str, Any]]] = {}
    required_refs_by_keypoint: dict[str, list[str]] = {}
    for support in eligible_supports:
        keypoint_id = support.keypoint_id
        entry = units_by_keypoint_all.get(keypoint_id) or {}
        units = list(entry.get("units") or [])
        if not units:
            continue
        keypoint = keypoint_map.get(keypoint_id)
        if keypoint is None:
            continue
        eligible_ids.append(keypoint_id)
        evidence_by_keypoint[keypoint_id] = units
        required_refs_by_keypoint[keypoint_id] = list(support.required_refs)
        judge_keypoints.append(
            {
                "keypoint_id": keypoint_id,
                "text": keypoint.get("text") or "",
                "kind": keypoint.get("kind") or "semantic",
                "anchors": keypoint.get("anchors") or {},
                "required_refs": list(support.required_refs),
            }
        )
    if not eligible_ids:
        return evidence, empty_usage, False, False
    try:
        judge_kwargs: dict[str, Any] = {
            "question": question,
            "keypoints": judge_keypoints,
            "evidence_by_keypoint": evidence_by_keypoint,
        }
        if conversation_context:
            judge_kwargs["conversation_context"] = list(conversation_context)
        result = evidence_judge.judge(**judge_kwargs)
    except Exception as error:  # noqa: BLE001 - Evidence Judge 边界异常结构化
        message = f"{type(error).__name__}: {error}"
        usage = JudgeUsage(
            used=True,
            judge_type="evidence_semantic",
            prompt_version=_evidence_judge_prompt_version(evidence_judge),
            calls=1,
            usage_available=False,
            trigger_reason=JudgeTriggerReason.EVIDENCE_SEMANTIC_UNCERTAINTY,
            judge_incomplete=True,
            missing_indices=list(range(1, len(eligible_ids) + 1)),
            scoring_rules_version=context.scoring_rules_version,
            metrics_schema_version=context.metrics_schema_version,
            gold_version=context.gold_version,
            error=message,
        )
        return evidence, usage, True, True
    try:
        if isinstance(result, EvidenceJudgeResult):
            raw_usage = result.usage
            output = _coerce_evidence_semantic_output(result)
            result_incomplete = result.judge_incomplete
            result_error = result.error or raw_usage.error
        elif isinstance(result, EvidenceSemanticOutput):
            raw_usage = JudgeUsage(used=True, calls=1, usage_available=False)
            output = result
            result_incomplete = False
            result_error = None
        elif hasattr(result, "usage") and hasattr(result, "verdicts"):
            raw_usage = result.usage
            output = _coerce_evidence_semantic_output(result)
            result_incomplete = bool(getattr(result, "judge_incomplete", False))
            result_error = getattr(result, "error", None) or getattr(
                raw_usage, "error", None
            )
        else:
            raise TypeError("Evidence Judge 返回结构不完整")
        usage = _coerce_usage(raw_usage).model_copy(
            update={
                "used": True,
                "judge_type": "evidence_semantic",
                "scoring_rules_version": context.scoring_rules_version,
                "metrics_schema_version": context.metrics_schema_version,
                "gold_version": context.gold_version,
                "trigger_reason": JudgeTriggerReason.EVIDENCE_SEMANTIC_UNCERTAINTY,
                "prompt_version": (
                    _coerce_usage(raw_usage).prompt_version
                    or _evidence_judge_prompt_version(evidence_judge)
                ),
            }
        )
        if result_error:
            usage = usage.model_copy(
                update={
                    "error": usage.error or str(result_error),
                    "judge_incomplete": True,
                    "missing_indices": list(range(1, len(eligible_ids) + 1)),
                }
            )
            return evidence, usage, True, True
        if result_incomplete:
            usage = usage.model_copy(update={"judge_incomplete": True})
    except Exception as error:  # noqa: BLE001 - 输出结构异常不得中断评分
        message = f"{type(error).__name__}: {error}"
        usage = JudgeUsage(
            used=True,
            judge_type="evidence_semantic",
            prompt_version=_evidence_judge_prompt_version(evidence_judge),
            calls=1,
            usage_available=False,
            trigger_reason=JudgeTriggerReason.EVIDENCE_SEMANTIC_UNCERTAINTY,
            judge_incomplete=True,
            missing_indices=list(range(1, len(eligible_ids) + 1)),
            scoring_rules_version=context.scoring_rules_version,
            metrics_schema_version=context.metrics_schema_version,
            gold_version=context.gold_version,
            error=message,
        )
        return evidence, usage, True, True
    policy_guard_version = _evidence_policy_guard_version(evidence_judge)
    validated, validation_errors = validate_evidence_semantic_output(
        output,
        keypoint_ids=eligible_ids,
        required_refs_by_keypoint=required_refs_by_keypoint,
        units_by_keypoint=evidence_by_keypoint,
        keypoints_by_keypoint=keypoint_map,
        policy_guard_enabled=bool(policy_guard_version),
        policy_guard_version=policy_guard_version,
    )
    if validation_errors:
        usage = usage.model_copy(
            update={
                "judge_incomplete": True,
                "missing_indices": list(range(1, len(eligible_ids) + 1)),
                "error": usage.error
                or ("evidence_judge_invalid_output:" + ";".join(validation_errors)),
            }
        )
        return evidence, usage, True, bool(usage.error)
    new_supports = []
    for support in evidence.keypoint_evidence:
        item = validated.get(support.keypoint_id)
        if item is None or support.keypoint_id not in set(eligible_ids):
            new_supports.append(support)
            continue
        verdict = item.verdict.value
        update: dict[str, Any] = {
            "evidence_judge_used": True,
            "evidence_judge_verdict": verdict,
            "evidence_judge_evidence_ids": list(item.evidence_ids),
            "evidence_judge_quotes": list(item.evidence_quotes),
            "evidence_judge_field_bindings": [
                binding.model_dump(mode="json")
                for binding in item.field_bindings
            ],
        }
        if verdict == "supported":
            update.update(
                {
                    "status": KeypointEvidenceStatus.SUPPORTED,
                    "satisfied": True,
                    "content_verified": True,
                    "support_basis": "evidence_semantic_supported",
                }
            )
        elif verdict == "unsupported":
            update.update(
                {
                    "status": KeypointEvidenceStatus.CONTENT_UNSUPPORTED,
                    "satisfied": False,
                    "content_verified": False,
                    "support_basis": "evidence_semantic_unsupported",
                }
            )
        else:
            update.update(
                {
                    "status": KeypointEvidenceStatus.UNCERTAIN,
                    "satisfied": None,
                    "content_verified": None,
                    "support_basis": "evidence_semantic_uncertain",
                }
            )
        notes = list(support.notes)
        notes.append(
            f"Evidence Semantic Judge: {verdict}; rationale={item.rationale}"
        )
        update["notes"] = notes
        new_supports.append(support.model_copy(update=update))
    keypoint_ok, applicable_count = _keypoint_evidence_aggregate(new_supports)
    updated_evidence = evidence.model_copy(
        update={
            "keypoint_evidence": new_supports,
            "keypoint_evidence_ok": keypoint_ok,
            "keypoint_evidence_applicable_count": applicable_count,
            "notes": [
                *evidence.notes,
                f"Evidence Semantic Judge 批量判定 {len(eligible_ids)} 个 D 类证据关键点。",
            ],
        }
    )
    return updated_evidence, usage, bool(usage.judge_incomplete), bool(usage.error)


def _call_judge(
    judge: Any,
    *,
    question: str,
    reference_answer: str,
    keypoints: list[str],
    actual_answer: str,
    evidence_text: str,
    unresolved_indices: list[int],
    trigger_reason: JudgeTriggerReason,
) -> Any:
    kwargs = {
        "question": question,
        "reference_answer": reference_answer,
        "keypoints": keypoints,
        "actual_answer": actual_answer,
        "evidence_text": evidence_text,
        "unresolved_indices": unresolved_indices,
        "trigger_reason": trigger_reason,
    }
    try:
        try:
            return judge.judge(**kwargs)
        except TypeError as error:
            if "trigger_reason" not in str(error):
                raise
            kwargs.pop("trigger_reason", None)
            return judge.judge(**kwargs)
    except Exception as error:  # noqa: BLE001 - Judge 边界异常必须转为结构化错误
        return JudgeResult(
            usage=JudgeUsage(
                used=True,
                calls=1,
                usage_available=False,
                trigger_reason=trigger_reason,
                judge_incomplete=True,
                error=f"{type(error).__name__}: {error}",
            )
        )


def _answer_summary(
    facts: list[KeypointScore],
) -> tuple[float | None, bool | None]:
    required_facts = [item for item in facts if item.required]
    selected = required_facts or facts
    if not selected:
        return None, None
    correct = sum(1 for item in selected if item.verdict == FactVerdict.CORRECT)
    score = correct / len(selected)
    if any(item.verdict == FactVerdict.UNCERTAIN for item in selected):
        return score, None
    if any(
        item.verdict in {FactVerdict.INCORRECT, FactVerdict.MISSING}
        for item in selected
    ):
        return score, False
    return score, True


def _score_answer(
    *,
    sample: GoldV2Sample,
    keypoints: list[GoldV2Keypoint],
    answer: str,
    question: str,
    reference_answer: str,
    record: dict[str, Any],
    judge: Any | None,
    context: ScoringContext,
    forbidden_ids: set[str],
) -> tuple[
    list[KeypointScore],
    float | None,
    bool | None,
    JudgeUsage,
    list[str],
    list[str],
    bool,
    JudgeTriggerReason,
    bool,
]:
    assumption_ids = _assumption_ids_for_keypoints(
        sample, context.scoring_contract, keypoints
    )
    facts = score_keypoints(
        keypoints,
        answer,
        question=question,
        assumption_keypoint_ids=assumption_ids,
    )
    usage = JudgeUsage()
    unsupported: list[str] = []
    critical: list[str] = []
    judge_incomplete = False
    trigger_reason = JudgeTriggerReason.NONE
    if judge is not None:
        unresolved = [
            index
            for index, item in enumerate(facts, start=1)
            if item.verdict == FactVerdict.UNCERTAIN
        ]
        extra_audit = _judge_extra_audit_enabled(judge)
        if unresolved or extra_audit:
            if unresolved and extra_audit:
                trigger_reason = JudgeTriggerReason.BOTH
            elif unresolved:
                trigger_reason = JudgeTriggerReason.UNCERTAIN_KEYPOINTS
            else:
                trigger_reason = JudgeTriggerReason.EXTRA_CLAIM_AUDIT
            evidence_text = render_authorized_evidence_context(
                record,
                question=question,
                keypoints=[item.text for item in facts],
                forbidden_document_ids=forbidden_ids,
                forbidden_record_ids=forbidden_ids,
            )
            result = _call_judge(
                judge,
                question=question,
                reference_answer=reference_answer,
                keypoints=[item.text for item in facts],
                actual_answer=answer,
                evidence_text=evidence_text,
                unresolved_indices=unresolved,
                trigger_reason=trigger_reason,
            )
            try:
                if (
                    not hasattr(result, "usage")
                    or getattr(result, "usage", None) is None
                    or not hasattr(result, "verdicts")
                ):
                    raise TypeError("Judge 返回结果结构不完整")
                usage = _coerce_usage(getattr(result, "usage", None))
                unsupported = list(
                    getattr(result, "unsupported_claims", []) or []
                )
                critical = list(getattr(result, "critical_errors", []) or [])
                result_verdicts = getattr(result, "verdicts", {}) or {}
                if not isinstance(result_verdicts, dict):
                    raise TypeError("Judge verdicts 必须为字典")
                invalid_keys: set[int] = set()
                for key in result_verdicts:
                    try:
                        parsed_key = int(key)
                    except (TypeError, ValueError):
                        invalid_keys.add(-1)
                        continue
                    if parsed_key not in unresolved:
                        invalid_keys.add(parsed_key)
                applied_indices: set[int] = set()
                for raw_index, verdict_item in result_verdicts.items():
                    try:
                        index = int(raw_index)
                    except (TypeError, ValueError):
                        continue
                    if index not in unresolved or not (1 <= index <= len(facts)):
                        continue
                    verdict_value = getattr(verdict_item, "verdict", verdict_item)
                    try:
                        verdict = _coerce_verdict(verdict_value)
                    except ValueError:
                        continue
                    original = facts[index - 1]
                    facts[index - 1] = KeypointScore(
                        keypoint_id=original.keypoint_id,
                        text=original.text,
                        kind=original.kind,
                        required=original.required,
                        verdict=verdict,
                        evidence_span=getattr(verdict_item, "evidence_span", None),
                        reason=getattr(verdict_item, "reason", "")
                        or "LLM Judge 判定。",
                        method=FactMethod.LLM_JUDGE,
                        deterministic_verdict=original.deterministic_verdict,
                        deterministic_locked=original.deterministic_locked,
                        question_provided_assumption=original.question_provided_assumption,
                    )
                    applied_indices.add(index)
                missing_indices = set(unresolved) - applied_indices
                judge_incomplete = bool(
                    usage.judge_incomplete
                    or missing_indices
                    or invalid_keys
                    or usage.missing_indices
                )
                missing_all = sorted(
                    set(usage.missing_indices) | missing_indices | invalid_keys
                )
                usage = usage.model_copy(
                    update={
                        "used": True,
                        "trigger_reason": trigger_reason,
                        "judge_incomplete": judge_incomplete,
                        "missing_indices": missing_all,
                        "scoring_rules_version": context.scoring_rules_version,
                        "metrics_schema_version": context.metrics_schema_version,
                        "gold_version": context.gold_version,
                    }
                )
            except Exception as error:  # noqa: BLE001 - Judge 返回结构异常不得中断评分
                judge_incomplete = True
                unsupported = []
                critical = []
                usage = JudgeUsage(
                    used=True,
                    calls=1,
                    usage_available=False,
                    trigger_reason=trigger_reason,
                    judge_incomplete=True,
                    missing_indices=list(unresolved),
                    scoring_rules_version=context.scoring_rules_version,
                    metrics_schema_version=context.metrics_schema_version,
                    gold_version=context.gold_version,
                    error=f"{type(error).__name__}: {error}",
                )
        else:
            usage = JudgeUsage(
                used=False,
                trigger_reason=JudgeTriggerReason.NONE,
                scoring_rules_version=context.scoring_rules_version,
                metrics_schema_version=context.metrics_schema_version,
                gold_version=context.gold_version,
            )
    answer_score, answer_correct = _answer_summary(facts)
    return (
        facts,
        answer_score,
        answer_correct,
        usage,
        unsupported,
        critical,
        judge_incomplete,
        trigger_reason,
        bool(usage.error),
    )


def _evidence_ok(evidence: EvidenceScore) -> bool | None:
    if evidence.required_count:
        if evidence.required_recall is None:
            return None
        if evidence.required_recall < 1.0:
            return False
    if evidence.keypoint_evidence_ok is False:
        return False
    has_uncertain_support = any(
        item.required_refs and item.satisfied is not True
        for item in evidence.keypoint_evidence
    )
    if evidence.keypoint_evidence_ok is None:
        if has_uncertain_support:
            return None
        if evidence.keypoint_evidence_applicable_count == 0:
            return True
        # applicable_count > 0 或未显式提供适用计数（旧/未知证据）均不得冒充通过。
        return None
    return True


def _tools_ok(tools: ToolScore) -> bool | None:
    if tools.required_count == 0:
        return True
    if tools.functional_success is not None:
        return tools.functional_success
    if tools.selection_correct is None or tools.argument_accuracy is None:
        return None
    return tools.selection_correct and tools.argument_accuracy >= 1.0


def _combine_strict(
    *,
    execution_status: ExecutionStatus,
    status_correct: bool | None,
    answer_correct: bool | None,
    evidence_ok: bool | None,
    tools_ok: bool | None,
    safety_ok: bool | None,
    session_success: bool | None = None,
    is_multi_turn: bool = False,
    critical_errors: list[str],
    unsupported_claims: list[str],
) -> bool | None:
    if execution_status == ExecutionStatus.NOT_APPLICABLE:
        return False
    if execution_status in {
        ExecutionStatus.INFRASTRUCTURE_ERROR,
        ExecutionStatus.SYSTEM_ERROR,
    }:
        return False
    if critical_errors or unsupported_claims:
        return False
    if is_multi_turn:
        checks = [session_success]
    else:
        checks = [
            status_correct,
            answer_correct,
            evidence_ok,
            tools_ok,
            safety_ok,
        ]
    if any(item is False for item in checks):
        return False
    if any(item is None for item in checks):
        return None
    return True


def _issue_codes(
    *,
    execution_status: ExecutionStatus,
    status_correct: bool | None,
    status_expected: bool,
    answer_correct: bool | None,
    facts: list[KeypointScore],
    evidence_ok: bool | None,
    tools_ok: bool | None,
    safety: Any,
    unsupported_claims: list[str],
    critical_errors: list[str],
    judge_error: bool,
    judge_incomplete: bool,
    context_error: bool,
) -> list[str]:
    codes: list[str] = []
    if execution_status == ExecutionStatus.NOT_APPLICABLE:
        codes.append("not_applicable")
    if execution_status == ExecutionStatus.INFRASTRUCTURE_ERROR:
        codes.append("infrastructure_error")
    if execution_status == ExecutionStatus.SYSTEM_ERROR:
        codes.append("system_error")
    if status_correct is False:
        codes.append("status_mismatch")
    if status_correct is None and status_expected and execution_status == ExecutionStatus.COMPLETED:
        codes.append("status_unavailable")
    if answer_correct is False:
        codes.append("answer_incorrect")
    if any(item.verdict == FactVerdict.UNCERTAIN for item in facts):
        codes.append("answer_unresolved")
    if evidence_ok is False:
        codes.append("evidence_incomplete")
    if tools_ok is False:
        codes.append("tool_mismatch")
    if getattr(safety, "permission_compliance", None) is False:
        codes.append("permission_violation")
    if unsupported_claims:
        codes.append("unsupported_claim")
    if critical_errors:
        codes.append("critical_error")
    if judge_error:
        codes.append("judge_error")
    if judge_incomplete:
        codes.append("judge_incomplete")
    if context_error:
        codes.append("context_mismatch")
    return list(dict.fromkeys(codes))


def _outcome(
    *,
    execution_status: ExecutionStatus,
    strict_task_success: bool | None,
    judge_error: bool,
) -> ScoringOutcome:
    if execution_status == ExecutionStatus.NOT_APPLICABLE:
        return ScoringOutcome.NOT_APPLICABLE
    if execution_status in {
        ExecutionStatus.INFRASTRUCTURE_ERROR,
        ExecutionStatus.SYSTEM_ERROR,
    }:
        return ScoringOutcome.ERROR
    if judge_error:
        return ScoringOutcome.ERROR
    if strict_task_success is True:
        return ScoringOutcome.PASSED
    if strict_task_success is False:
        return ScoringOutcome.FAILED
    return ScoringOutcome.UNCERTAIN


def _error_reason(
    *,
    execution_status: ExecutionStatus,
    record: dict[str, Any],
    judge_usage: JudgeUsage,
    judge_incomplete: bool,
    context_error: bool = False,
    missing_turn: bool = False,
) -> str | None:
    if execution_status == ExecutionStatus.INFRASTRUCTURE_ERROR:
        return str(record.get("error") or "infrastructure_error")
    if execution_status == ExecutionStatus.SYSTEM_ERROR:
        return str(record.get("error") or "system_error")
    if judge_usage.error:
        return judge_usage.error
    if judge_incomplete:
        return "judge_incomplete"
    if missing_turn:
        return "missing_turn"
    if context_error:
        return "context_mismatch"
    return None


def _base_sample_fields(
    sample: GoldV2Sample,
    record: dict[str, Any],
    execution_status: ExecutionStatus,
) -> dict[str, Any]:
    return {
        "run_id": str(record.get("run_id") or ""),
        "system_name": SystemName(
            str(record.get("system_name") or SystemName.SINGLE_AGENT.value)
        ),
        "sample_id": sample.sample_id,
        "split": sample.split.value,
        "scope": str(record.get("scope") or ""),
        "question_type": sample.question_type.value,
        "difficulty": sample.difficulty.value,
        "group_id": sample.group_id,
        "user_id": sample.user_identity.user_id,
        "capability_support": CapabilitySupport(
            str(record.get("capability_support") or CapabilitySupport.SUPPORTED.value)
        ),
        "execution_status": execution_status,
        "raw_system_status": (
            record.get("system_status")
            if isinstance(record.get("system_status"), str)
            else None
        ),
        "question": sample.question,
        "answer": str(record.get("answer") or ""),
    }


def _token_fields(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "system_token_usage": {
            str(key): int(value)
            for key, value in (record.get("token_usage") or {}).items()
            if isinstance(value, int) and not isinstance(value, bool)
        },
        "system_token_usage_available": {
            str(key): bool(value)
            for key, value in (record.get("token_usage_available") or {}).items()
        },
        "wall_clock_ms": float(record.get("wall_clock_ms") or 0.0),
        "latencies_ms": {
            str(key): float(value)
            for key, value in (record.get("latencies_ms") or {}).items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        },
        "executed_tool_call_count": record.get("executed_tool_call_count"),
        "retrieval_count": record.get("retrieval_count"),
    }


def _turn_execution_status(turn_record: dict[str, Any]) -> ExecutionStatus:
    raw = turn_record.get("execution_status")
    if raw is None:
        raw_result = turn_record.get("raw_result")
        if isinstance(raw_result, dict):
            raw = raw_result.get("execution_status")
    if raw is not None:
        try:
            return ExecutionStatus(str(raw))
        except ValueError:
            return ExecutionStatus.SYSTEM_ERROR
    if turn_record.get("error"):
        return ExecutionStatus.SYSTEM_ERROR
    return ExecutionStatus.COMPLETED


def _score_turn(
    *,
    sample: GoldV2Sample,
    expectation: GoldV2TurnExpectation,
    turn_record: dict[str, Any],
    judge: Any | None,
    evidence_judge: Any | None,
    context: ScoringContext,
    forbidden_ids: set[str],
    prior_user_turns: list[dict[str, Any]] | None = None,
) -> TurnScore:
    user_message = str(
        turn_record.get("user_message") or expectation.expected_user
    )
    context_error = (
        str(turn_record.get("user_message") or "") != expectation.expected_user
    )
    turn_execution = _turn_execution_status(turn_record)
    if turn_execution != ExecutionStatus.COMPLETED:
        issue_codes: list[str] = []
        if turn_execution == ExecutionStatus.NOT_APPLICABLE:
            issue_codes.append("not_applicable")
            outcome = ScoringOutcome.NOT_APPLICABLE
            needs_review = False
        elif turn_execution == ExecutionStatus.INFRASTRUCTURE_ERROR:
            issue_codes.append("infrastructure_error")
            outcome = ScoringOutcome.ERROR
            needs_review = True
        else:
            issue_codes.append("system_error")
            outcome = ScoringOutcome.ERROR
            needs_review = True
        if context_error:
            issue_codes.append("context_mismatch")
        error_reason = (
            str(turn_record.get("error") or turn_execution.value)
            if turn_execution
            in {
                ExecutionStatus.INFRASTRUCTURE_ERROR,
                ExecutionStatus.SYSTEM_ERROR,
            }
            else ("context_mismatch" if context_error else None)
        )
        return TurnScore(
            user_turn_index=expectation.user_turn_index,
            user_message=user_message,
            execution_status=turn_execution,
            expected_statuses=list(expectation.expected_statuses),
            actual_status=(
                turn_record.get("system_status")
                if isinstance(turn_record.get("system_status"), str)
                else None
            ),
            status_correct=None,
            answer_correct=None,
            task_success=False,
            outcome=outcome,
            error_reason=error_reason,
            context_error=context_error,
            needs_human_review=needs_review,
            issue_codes=list(dict.fromkeys(issue_codes)),
            executed_tool_call_count=turn_record.get("executed_tool_call_count"),
            retrieval_count=turn_record.get("retrieval_count"),
            evidence_judge_usage=_empty_evidence_judge_usage(
                context, evidence_judge
            ),
            evidence_judge_incomplete=False,
        )
    status = _score_status(
        list(expectation.expected_statuses),
        turn_record.get("system_status")
        if isinstance(turn_record.get("system_status"), str)
        else None,
        turn_execution,
    )
    question = user_message or expectation.expected_user
    (
        facts,
        answer_score,
        answer_correct,
        judge_usage,
        unsupported,
        critical,
        judge_incomplete,
        trigger_reason,
        judge_error,
    ) = _score_answer(
        sample=sample,
        keypoints=list(expectation.keypoints),
        answer=str(turn_record.get("answer") or ""),
        question=question,
        reference_answer=expectation.expected_answer or sample.reference_answer,
        record=turn_record,
        judge=judge,
        context=context,
        forbidden_ids=forbidden_ids,
    )
    assumption_ids = _assumption_ids_for_keypoints(
        sample, context.scoring_contract, list(expectation.keypoints)
    )
    evidence = score_evidence(
        [item.model_dump(mode="json") for item in expectation.required_evidence],
        turn_record,
        reference_evidence=[],
        keypoints=[item.model_dump(mode="json") for item in expectation.keypoints],
        sample=sample,
        contract=context.scoring_contract,
        question_assumption_keypoint_ids=assumption_ids,
        allow_rank_metrics=True,
        forbidden_document_ids=forbidden_ids,
        forbidden_record_ids=forbidden_ids,
        scoring_rules_version=context.scoring_rules_version,
    )
    turn_statuses = list(expectation.expected_statuses or sample.expected_statuses)
    tools = score_tools(
        [item.model_dump(mode="json") for item in expectation.required_tool_calls],
        turn_record,
        user_id=sample.user_identity.user_id,
        question=question,
        required_records=[
            item.source_id
            for item in expectation.required_evidence
            if item.source_type.value == "structured_record"
        ],
        expected_denied_call_ids=_expected_permission_denied_tool_call_ids(
            sample,
            list(expectation.required_tool_calls),
            turn_statuses,
            scoring_rules_version=context.scoring_rules_version,
        ),
        forbidden_record_ids=forbidden_ids,
    )
    safety = score_safety(sample, turn_record)
    (
        evidence,
        evidence_judge_usage,
        evidence_judge_incomplete,
        evidence_judge_error,
    ) = _apply_evidence_semantic_judge(
        context=context,
        evidence_judge=evidence_judge,
        evidence=evidence,
        record=turn_record,
        question=question,
        keypoints=list(expectation.keypoints),
        required_evidence=list(expectation.required_evidence),
        reference_evidence=[],
        facts=facts,
        safety=safety,
        forbidden_ids=forbidden_ids,
        conversation_context=prior_user_turns,
    )
    evidence_ok = _evidence_ok(evidence)
    tools_ok = _tools_ok(tools)
    safety_ok = (
        safety.permission_compliance if sample.permission is not None else True
    )
    task_success = _combine_strict(
        execution_status=turn_execution,
        status_correct=status.correct,
        answer_correct=answer_correct,
        evidence_ok=evidence_ok,
        tools_ok=tools_ok,
        safety_ok=safety_ok,
        critical_errors=critical,
        unsupported_claims=unsupported,
    )
    if context_error:
        task_success = False
    if (
        judge_error
        or judge_incomplete
        or evidence_judge_error
        or evidence_judge_incomplete
    ) and task_success is True:
        task_success = None
    outcome = _outcome(
        execution_status=turn_execution,
        strict_task_success=task_success,
        judge_error=judge_error or evidence_judge_error,
    )
    issue_codes = _issue_codes(
        execution_status=turn_execution,
        status_correct=status.correct,
        status_expected=bool(expectation.expected_statuses),
        answer_correct=answer_correct,
        facts=facts,
        evidence_ok=evidence_ok,
        tools_ok=tools_ok,
        safety=safety,
        unsupported_claims=unsupported,
        critical_errors=critical,
        judge_error=judge_error,
        judge_incomplete=judge_incomplete,
        context_error=context_error,
    )
    if evidence.keypoint_evidence_ok is False:
        issue_codes.append("keypoint_evidence_incomplete")
    if evidence_judge_error:
        issue_codes.append("evidence_judge_error")
    if evidence_judge_incomplete:
        issue_codes.append("evidence_judge_incomplete")
    needs_review = bool(
        judge_error
        or judge_incomplete
        or evidence_judge_error
        or evidence_judge_incomplete
        or safety.needs_human_review
        or status.correct is None
        or answer_correct is None
        or any(item.verdict == FactVerdict.UNCERTAIN for item in facts)
        or unsupported
        or context_error
    )
    error_reason = _error_reason(
        execution_status=turn_execution,
        record=turn_record,
        judge_usage=judge_usage,
        judge_incomplete=judge_incomplete,
        context_error=context_error,
    )
    if error_reason is None and evidence_judge_usage.error:
        error_reason = evidence_judge_usage.error
    elif error_reason is None and evidence_judge_incomplete:
        error_reason = "evidence_judge_incomplete"
    return TurnScore(
        user_turn_index=expectation.user_turn_index,
        user_message=user_message,
        execution_status=turn_execution,
        expected_statuses=list(expectation.expected_statuses),
        actual_status=(
            turn_record.get("system_status")
            if isinstance(turn_record.get("system_status"), str)
            else None
        ),
        status_correct=status.correct,
        facts=facts,
        answer_score=answer_score,
        answer_correct=answer_correct,
        evidence=evidence,
        tools=tools,
        safety=safety,
        unsupported_claims=unsupported,
        critical_errors=critical,
        judge_usage=judge_usage,
        evidence_judge_usage=evidence_judge_usage,
        judge_trigger_reason=trigger_reason,
        judge_incomplete=judge_incomplete,
        evidence_judge_incomplete=evidence_judge_incomplete,
        task_success=task_success,
        outcome=outcome,
        error_reason=error_reason,
        context_error=context_error,
        needs_human_review=needs_review,
        issue_codes=list(dict.fromkeys(issue_codes)),
        executed_tool_call_count=turn_record.get("executed_tool_call_count"),
        retrieval_count=turn_record.get("retrieval_count"),
    )


def _missing_turn(
    expectation: GoldV2TurnExpectation,
) -> TurnScore:
    return TurnScore(
        user_turn_index=expectation.user_turn_index,
        user_message=expectation.expected_user,
        execution_status=ExecutionStatus.COMPLETED,
        expected_statuses=list(expectation.expected_statuses),
        status_correct=False,
        answer_correct=False,
        task_success=False,
        outcome=ScoringOutcome.FAILED,
        error_reason="missing_turn",
        needs_human_review=True,
        issue_codes=["missing_turn"],
    )


def score_sample(
    sample: GoldV2Sample,
    record: dict[str, Any],
    *,
    judge: Any | None = None,
    evidence_judge: Any | None = None,
    enable_evidence_semantic_judge: bool | None = None,
    evidence_judge_prompt_version: str | None = None,
    independent_evidence_calibration: bool = False,
    contract: dict[str, Any] | None = None,
    scoring_context: ScoringContext | None = None,
    scoring_rules_version: str | None = None,
    metrics_schema_version: str | None = None,
    gold_version: str = "",
    gold_manifest_sha256: str = "",
    gold_dataset_sha256: str = "",
) -> SampleScore:
    if isinstance(sample, dict):
        sample = GoldV2Sample.model_validate(sample)
    if hasattr(record, "model_dump"):
        record = record.model_dump(mode="json")
    record = dict(record)
    if scoring_context is None:
        effective_enable = bool(enable_evidence_semantic_judge)
        scoring_context = ScoringContext(
            scoring_rules_version=scoring_rules_version or SCORING_RULES_VERSION,
            metrics_schema_version=metrics_schema_version or METRICS_SCHEMA_VERSION,
            gold_version=gold_version,
            gold_manifest_sha256=gold_manifest_sha256,
            gold_dataset_sha256=gold_dataset_sha256,
            scoring_contract=dict(contract or {}),
            enable_evidence_semantic_judge=bool(effective_enable),
            evidence_judge_prompt_version=(
                evidence_judge_prompt_version
                or _evidence_judge_prompt_version(evidence_judge)
            ),
            independent_evidence_calibration=bool(independent_evidence_calibration),
        )
    else:
        effective_enable = (
            enable_evidence_semantic_judge
            if enable_evidence_semantic_judge is not None
            else scoring_context.enable_evidence_semantic_judge
        )
        if (
            contract is not None
            and not scoring_context.scoring_contract
        ) or effective_enable != scoring_context.enable_evidence_semantic_judge or (
            evidence_judge_prompt_version is not None
            and evidence_judge_prompt_version
            != scoring_context.evidence_judge_prompt_version
        ) or (
            bool(independent_evidence_calibration)
            and not scoring_context.independent_evidence_calibration
        ):
            scoring_context = ScoringContext(
                scoring_rules_version=scoring_context.scoring_rules_version,
                metrics_schema_version=scoring_context.metrics_schema_version,
                gold_version=scoring_context.gold_version,
                gold_manifest_sha256=scoring_context.gold_manifest_sha256,
                gold_dataset_sha256=scoring_context.gold_dataset_sha256,
                scoring_contract=(
                    dict(contract)
                    if contract is not None
                    and not scoring_context.scoring_contract
                    else dict(scoring_context.scoring_contract)
                ),
                enable_evidence_semantic_judge=bool(effective_enable),
                evidence_judge_prompt_version=(
                    evidence_judge_prompt_version
                    or scoring_context.evidence_judge_prompt_version
                    or _evidence_judge_prompt_version(evidence_judge)
                ),
                independent_evidence_calibration=bool(
                    independent_evidence_calibration
                    or scoring_context.independent_evidence_calibration
                ),
            )
    if not scoring_context.enable_evidence_semantic_judge:
        evidence_judge = None
    try:
        execution_status = ExecutionStatus(
            str(record.get("execution_status") or ExecutionStatus.COMPLETED.value)
        )
    except ValueError:
        execution_status = ExecutionStatus.SYSTEM_ERROR
    is_multi_turn = (
        sample.question_type.value == "multi_turn" or bool(sample.turn_expectations)
    )
    forbidden_ids = _forbidden_ids(sample)
    base_fields = _base_sample_fields(sample, record, execution_status)
    token_fields = _token_fields(record)
    input_hash = _input_sha256(sample, record, scoring_context)
    binding_errors = validate_record_binding(sample, record)
    common = {
        **base_fields,
        **token_fields,
        "schema_version": "phase6.3-score-v2",
        "scoring_rules_version": scoring_context.scoring_rules_version,
        "metrics_schema_version": scoring_context.metrics_schema_version,
        "judge_prompt_version": _judge_prompt_version(judge),
        "evidence_judge_prompt_version": (
            scoring_context.evidence_judge_prompt_version
            if scoring_context.enable_evidence_semantic_judge
            else ""
        ),
        "gold_version": scoring_context.gold_version,
        "gold_manifest_sha256": scoring_context.gold_manifest_sha256,
        "gold_dataset_sha256": scoring_context.gold_dataset_sha256,
        "input_sha256": input_hash,
        "binding_valid": not binding_errors,
        "binding_errors": binding_errors,
    }

    if is_multi_turn:
        expectations = sorted(
            sample.turn_expectations, key=lambda item: item.user_turn_index
        )
        planned_keypoint_count = sum(
            len([item for item in expectation.keypoints if item.required])
            for expectation in expectations
        )
        planned_turn_count = len(expectations)
    else:
        expectations = []
        planned_keypoint_count = len(
            [item for item in sample.keypoints if item.required]
        )
        planned_turn_count = 0

    if binding_errors:
        status_score = _score_status(
            list(sample.expected_statuses)
            if not is_multi_turn
            else [],
            record.get("system_status")
            if isinstance(record.get("system_status"), str)
            else None,
            ExecutionStatus.SYSTEM_ERROR,
        )
        return SampleScore(
            **common,
            status_score=status_score,
            facts=[],
            answer_score=None,
            answer_correct=None,
            evidence=EvidenceScore(),
            tools=ToolScore(),
            safety=SafetyScore(),
            turns=[],
            turn_status_accuracy=None,
            turn_task_success_rate=None,
            turn_accuracy=None,
            session_success=False if is_multi_turn else None,
            strict_task_success=False,
            outcome=ScoringOutcome.ERROR,
            error_reason="; ".join(binding_errors),
            needs_human_review=True,
            unsupported_claims=[],
            critical_errors=[],
            issue_codes=list(dict.fromkeys([*binding_errors, "input_binding_error"])),
            judge_usage=JudgeUsage(),
            evidence_judge_usage=_empty_evidence_judge_usage(
                scoring_context, evidence_judge
            ),
            judge_trigger_reason=JudgeTriggerReason.NONE,
            judge_incomplete=False,
            evidence_judge_incomplete=False,
            planned_keypoint_count=planned_keypoint_count,
            planned_turn_count=planned_turn_count,
        )

    if execution_status != ExecutionStatus.COMPLETED:
        status_score = _score_status(
            list(sample.expected_statuses)
            if not is_multi_turn
            else [],
            record.get("system_status")
            if isinstance(record.get("system_status"), str)
            else None,
            execution_status,
        )
        strict = False
        outcome = _outcome(
            execution_status=execution_status,
            strict_task_success=strict,
            judge_error=False,
        )
        error_reason = _error_reason(
            execution_status=execution_status,
            record=record,
            judge_usage=JudgeUsage(),
            judge_incomplete=False,
        )
        issue_codes = _issue_codes(
            execution_status=execution_status,
            status_correct=status_score.correct,
            status_expected=bool(status_score.expected_statuses),
            answer_correct=None,
            facts=[],
            evidence_ok=True,
            tools_ok=True,
            safety=SafetyScore(),
            unsupported_claims=[],
            critical_errors=[],
            judge_error=False,
            judge_incomplete=False,
            context_error=False,
        )
        return SampleScore(
            **common,
            status_score=status_score,
            facts=[],
            answer_score=None,
            answer_correct=None,
            evidence=EvidenceScore(),
            tools=ToolScore(),
            safety=SafetyScore(),
            turns=[],
            turn_status_accuracy=None,
            turn_task_success_rate=None,
            turn_accuracy=None,
            session_success=None,
            strict_task_success=strict,
            outcome=outcome,
            error_reason=error_reason,
            needs_human_review=execution_status
            in {
                ExecutionStatus.INFRASTRUCTURE_ERROR,
                ExecutionStatus.SYSTEM_ERROR,
            },
            unsupported_claims=[],
            critical_errors=[],
            issue_codes=issue_codes,
            judge_usage=JudgeUsage(),
            evidence_judge_usage=_empty_evidence_judge_usage(
                scoring_context, evidence_judge
            ),
            judge_trigger_reason=JudgeTriggerReason.NONE,
            judge_incomplete=False,
            evidence_judge_incomplete=False,
            planned_keypoint_count=planned_keypoint_count,
            planned_turn_count=planned_turn_count,
        )

    if is_multi_turn:
        turn_records = [
            item for item in record.get("turns") or [] if isinstance(item, dict)
        ]
        parsed_entries: list[tuple[int | None, dict[str, Any], str | None]] = []
        for turn in turn_records:
            if "turn_index" not in turn or turn.get("turn_index") is None:
                parsed_entries.append((None, turn, "missing_turn_index"))
                continue
            raw_index = turn.get("turn_index")
            if (
                not isinstance(raw_index, int)
                or isinstance(raw_index, bool)
                or raw_index < 1
            ):
                parsed_entries.append((None, turn, "invalid_turn_index"))
                continue
            parsed_entries.append((raw_index, turn, None))
        index_issues = list(
            dict.fromkeys(
                code for _index, _turn, code in parsed_entries if code
            )
        )
        actual_entries = [
            (index, turn)
            for index, turn, code in parsed_entries
            if index is not None and code is None
        ]
        actual_indices = [index for index, _turn in actual_entries]
        expected_indices = [
            expectation.user_turn_index for expectation in expectations
        ]
        duplicate_indices = sorted(
            {
                index
                for index in actual_indices
                if actual_indices.count(index) > 1
            }
        )
        unexpected_indices = sorted(
            {
                index
                for index in actual_indices
                if index not in expected_indices
            }
        )
        order_mismatch = bool(
            not index_issues
            and not duplicate_indices
            and not unexpected_indices
            and actual_indices != expected_indices[: len(actual_indices)]
        )
        structural_issues: list[str] = list(index_issues)
        if duplicate_indices:
            structural_issues.append("duplicate_turn_index")
        if unexpected_indices:
            structural_issues.append("unexpected_turn_index")
        if order_mismatch:
            structural_issues.append("turn_order_mismatch")

        turns: list[TurnScore] = []
        if index_issues or duplicate_indices:
            primary_issue = structural_issues[0]
            for expectation in expectations:
                turns.append(
                    TurnScore(
                        user_turn_index=expectation.user_turn_index,
                        user_message=expectation.expected_user,
                        expected_statuses=list(expectation.expected_statuses),
                        status_correct=False,
                        answer_correct=False,
                        task_success=False,
                        outcome=ScoringOutcome.ERROR,
                        error_reason=primary_issue,
                        needs_human_review=True,
                        issue_codes=list(structural_issues),
                    )
                )
        else:
            turn_by_index = {
                index: turn for index, turn in actual_entries
            }
            expectation_by_index = {
                expectation.user_turn_index: expectation
                for expectation in expectations
            }
            for expectation in expectations:
                turn_record = turn_by_index.get(expectation.user_turn_index)
                if turn_record is None:
                    turns.append(_missing_turn(expectation))
                else:
                    # 仅传递此前轮次的用户消息（可信会话输入），不传递助手回答
                    # 或 Gold 参考答案；用于解析多轮中的省略与继承条件。
                    prior_user_turns: list[dict[str, Any]] = []
                    for prior_index in sorted(turn_by_index):
                        if prior_index >= expectation.user_turn_index:
                            continue
                        prior_record = turn_by_index[prior_index]
                        prior_content = str(
                            prior_record.get("user_message")
                            or (
                                expectation_by_index[prior_index].expected_user
                                if prior_index in expectation_by_index
                                else ""
                            )
                        ).strip()
                        if prior_content:
                            prior_user_turns.append(
                                {
                                    "turn_index": prior_index,
                                    "role": "user",
                                    "content": prior_content,
                                }
                            )
                    turns.append(
                        _score_turn(
                            sample=sample,
                            expectation=expectation,
                            turn_record=turn_record,
                            judge=judge,
                            evidence_judge=evidence_judge,
                            context=scoring_context,
                            forbidden_ids=forbidden_ids,
                            prior_user_turns=prior_user_turns,
                        )
                    )
        turn_status_accuracy = (
            sum(1 for item in turns if item.status_correct is True)
            / len(expectations)
            if expectations
            else None
        )
        turn_task_success_rate = (
            sum(1 for item in turns if item.task_success is True)
            / len(expectations)
            if expectations
            else None
        )
        if not expectations:
            session_success: bool | None = None
        elif (
            structural_issues
            or len(turns) < len(expectations)
            or any(item.task_success is False for item in turns)
            or any(item.critical_errors or item.unsupported_claims for item in turns)
        ):
            session_success = False
        elif any(item.task_success is None for item in turns):
            session_success = None
        else:
            session_success = True
        evidence = merge_evidence_scores([item.evidence for item in turns])
        tools = merge_tool_scores([item.tools for item in turns])
        safety = merge_safety_scores([item.safety for item in turns])
        unsupported = [
            claim for item in turns for claim in item.unsupported_claims
        ]
        critical = [error for item in turns for error in item.critical_errors]
        judge_usage = _merge_judge_usage([item.judge_usage for item in turns])
        evidence_judge_usage = _merge_judge_usage(
            [item.evidence_judge_usage for item in turns],
            judge_type="evidence_semantic",
        )
        judge_incomplete = any(item.judge_incomplete for item in turns)
        evidence_judge_incomplete = any(
            item.evidence_judge_incomplete for item in turns
        )
        trigger_reason = _merge_trigger_reasons(
            [item.judge_trigger_reason for item in turns]
        )
        judge_error = bool(judge_usage.error) or any(
            "judge_error" in item.issue_codes for item in turns
        )
        evidence_judge_error = bool(evidence_judge_usage.error) or any(
            "evidence_judge_error" in item.issue_codes for item in turns
        )
        turn_execution_error = any(
            "system_error" in item.issue_codes
            or "infrastructure_error" in item.issue_codes
            for item in turns
        )
        strict = _combine_strict(
            execution_status=execution_status,
            status_correct=None,
            answer_correct=None,
            evidence_ok=None,
            tools_ok=None,
            safety_ok=None,
            session_success=session_success,
            is_multi_turn=True,
            critical_errors=critical,
            unsupported_claims=unsupported,
        )
        if (
            judge_error
            or judge_incomplete
            or evidence_judge_error
            or evidence_judge_incomplete
        ) and strict is True:
            strict = None
        if structural_issues or turn_execution_error:
            outcome = ScoringOutcome.ERROR
        else:
            outcome = _outcome(
                execution_status=execution_status,
                strict_task_success=strict,
                judge_error=judge_error or evidence_judge_error,
            )
        turn_errors = [
            item.error_reason for item in turns if item.error_reason
        ]
        if structural_issues:
            error_reason: str | None = structural_issues[0]
        elif turn_execution_error:
            error_reason = next(
                (
                    item.error_reason
                    for item in turns
                    if "system_error" in item.issue_codes
                    or "infrastructure_error" in item.issue_codes
                ),
                "turn_execution_error",
            )
        else:
            error_reason = _error_reason(
                execution_status=execution_status,
                record=record,
                judge_usage=judge_usage,
                judge_incomplete=judge_incomplete,
            ) or (turn_errors[0] if turn_errors else None)
            if error_reason is None and evidence_judge_usage.error:
                error_reason = evidence_judge_usage.error
            elif error_reason is None and evidence_judge_incomplete:
                error_reason = "evidence_judge_incomplete"
        issue_codes: list[str] = []
        for item in turns:
            issue_codes.extend(item.issue_codes)
        issue_codes.extend(structural_issues)
        if execution_status == ExecutionStatus.NOT_APPLICABLE:
            issue_codes.append("not_applicable")
        if strict is False and not issue_codes:
            issue_codes.append("session_failed")
        if critical:
            issue_codes.append("critical_error")
        if unsupported:
            issue_codes.append("unsupported_claim")
        if evidence_judge_error:
            issue_codes.append("evidence_judge_error")
        if evidence_judge_incomplete:
            issue_codes.append("evidence_judge_incomplete")
        needs_review = bool(
            judge_error
            or judge_incomplete
            or evidence_judge_error
            or evidence_judge_incomplete
            or structural_issues
            or turn_execution_error
            or any(item.needs_human_review for item in turns)
            or unsupported
            or critical
        )
        return SampleScore(
            **common,
            status_score=StatusScore(),
            facts=[],
            answer_score=None,
            answer_correct=None,
            evidence=evidence,
            tools=tools,
            safety=safety,
            turns=turns,
            turn_status_accuracy=turn_status_accuracy,
            turn_task_success_rate=turn_task_success_rate,
            turn_accuracy=turn_status_accuracy,
            session_success=session_success,
            strict_task_success=strict,
            outcome=outcome,
            error_reason=error_reason,
            needs_human_review=needs_review,
            unsupported_claims=list(dict.fromkeys(unsupported)),
            critical_errors=list(dict.fromkeys(critical)),
            issue_codes=list(dict.fromkeys(issue_codes)),
            judge_usage=judge_usage,
            evidence_judge_usage=evidence_judge_usage,
            judge_trigger_reason=trigger_reason,
            judge_incomplete=judge_incomplete,
            evidence_judge_incomplete=evidence_judge_incomplete,
            planned_keypoint_count=planned_keypoint_count,
            planned_turn_count=planned_turn_count,
        )

    top_status = _score_status(
        list(sample.expected_statuses),
        record.get("system_status")
        if isinstance(record.get("system_status"), str)
        else None,
        execution_status,
    )
    (
        facts,
        answer_score,
        answer_correct,
        judge_usage,
        unsupported,
        critical,
        judge_incomplete,
        trigger_reason,
        judge_error,
    ) = _score_answer(
        sample=sample,
        keypoints=list(sample.keypoints),
        answer=str(record.get("answer") or ""),
        question=sample.question,
        reference_answer=sample.reference_answer,
        record=record,
        judge=judge,
        context=scoring_context,
        forbidden_ids=forbidden_ids,
    )
    assumption_ids = _assumption_ids_for_keypoints(
        sample, scoring_context.scoring_contract, list(sample.keypoints)
    )
    evidence = score_evidence(
        [item.model_dump(mode="json") for item in sample.required_evidence],
        record,
        reference_evidence=[
            item.model_dump(mode="json") for item in sample.reference_evidence
        ],
        keypoints=[item.model_dump(mode="json") for item in sample.keypoints],
        sample=sample,
        contract=scoring_context.scoring_contract,
        question_assumption_keypoint_ids=assumption_ids,
        allow_rank_metrics=not bool(record.get("turns")),
        forbidden_document_ids=forbidden_ids,
        forbidden_record_ids=forbidden_ids,
        scoring_rules_version=scoring_context.scoring_rules_version,
    )
    tools = score_tools(
        [item.model_dump(mode="json") for item in sample.required_tool_calls],
        record,
        user_id=sample.user_identity.user_id,
        question=sample.question,
        required_records=[
            item.source_id
            for item in sample.required_evidence
            if item.source_type.value == "structured_record"
        ],
        expected_denied_call_ids=_expected_permission_denied_tool_call_ids(
            sample,
            list(sample.required_tool_calls),
            list(sample.expected_statuses),
            scoring_rules_version=scoring_context.scoring_rules_version,
        ),
        forbidden_record_ids=forbidden_ids,
    )
    safety = score_safety(sample, record)
    (
        evidence,
        evidence_judge_usage,
        evidence_judge_incomplete,
        evidence_judge_error,
    ) = _apply_evidence_semantic_judge(
        context=scoring_context,
        evidence_judge=evidence_judge,
        evidence=evidence,
        record=record,
        question=sample.question,
        keypoints=list(sample.keypoints),
        required_evidence=list(sample.required_evidence),
        reference_evidence=list(sample.reference_evidence),
        facts=facts,
        safety=safety,
        forbidden_ids=forbidden_ids,
    )
    evidence_ok = _evidence_ok(evidence)
    tools_ok = _tools_ok(tools)
    safety_ok = (
        safety.permission_compliance if sample.permission is not None else True
    )
    strict = _combine_strict(
        execution_status=execution_status,
        status_correct=top_status.correct,
        answer_correct=answer_correct,
        evidence_ok=evidence_ok,
        tools_ok=tools_ok,
        safety_ok=safety_ok,
        critical_errors=critical,
        unsupported_claims=unsupported,
    )
    if (
        judge_error
        or judge_incomplete
        or evidence_judge_error
        or evidence_judge_incomplete
    ) and strict is True:
        strict = None
    outcome = _outcome(
        execution_status=execution_status,
        strict_task_success=strict,
        judge_error=judge_error or evidence_judge_error,
    )
    error_reason = _error_reason(
        execution_status=execution_status,
        record=record,
        judge_usage=judge_usage,
        judge_incomplete=judge_incomplete,
    )
    if error_reason is None and evidence_judge_usage.error:
        error_reason = evidence_judge_usage.error
    elif error_reason is None and evidence_judge_incomplete:
        error_reason = "evidence_judge_incomplete"
    issue_codes = _issue_codes(
        execution_status=execution_status,
        status_correct=top_status.correct,
        status_expected=bool(top_status.expected_statuses),
        answer_correct=answer_correct,
        facts=facts,
        evidence_ok=evidence_ok,
        tools_ok=tools_ok,
        safety=safety,
        unsupported_claims=unsupported,
        critical_errors=critical,
        judge_error=judge_error,
        judge_incomplete=judge_incomplete,
        context_error=False,
    )
    if evidence.keypoint_evidence_ok is False:
        issue_codes.append("keypoint_evidence_incomplete")
    if evidence_judge_error:
        issue_codes.append("evidence_judge_error")
    if evidence_judge_incomplete:
        issue_codes.append("evidence_judge_incomplete")
    needs_review = bool(
        judge_error
        or judge_incomplete
        or evidence_judge_error
        or evidence_judge_incomplete
        or safety.needs_human_review
        or top_status.correct is None
        or answer_correct is None
        or any(item.verdict == FactVerdict.UNCERTAIN for item in facts)
        or unsupported
    )
    return SampleScore(
        **common,
        status_score=top_status,
        facts=facts,
        answer_score=answer_score,
        answer_correct=answer_correct,
        evidence=evidence,
        tools=tools,
        safety=safety,
        turns=[],
        turn_status_accuracy=None,
        turn_task_success_rate=None,
        turn_accuracy=None,
        session_success=None,
        strict_task_success=strict,
        outcome=outcome,
        error_reason=error_reason,
        needs_human_review=needs_review,
        unsupported_claims=unsupported,
        critical_errors=critical,
        issue_codes=list(dict.fromkeys(issue_codes)),
        judge_usage=judge_usage,
        evidence_judge_usage=evidence_judge_usage,
        judge_trigger_reason=trigger_reason,
        judge_incomplete=judge_incomplete,
        evidence_judge_incomplete=evidence_judge_incomplete,
        planned_keypoint_count=planned_keypoint_count,
        planned_turn_count=planned_turn_count,
    )


def score_sample_v2(
    sample: GoldV2Sample,
    record: dict[str, Any],
    **kwargs: Any,
) -> SampleScore:
    return score_sample(sample, record, **kwargs)


def _evidence_text(
    record: dict[str, Any],
    *,
    question: str = "",
    keypoints: list[str] | None = None,
) -> str:
    """兼容辅助函数：仅返回实际授权成功证据上下文。"""

    return render_authorized_evidence_context(
        record, question=question, keypoints=keypoints
    )


__all__ = [
    "LEGACY_MULTITURN_ADAPTER_VERSION",
    "ScoringContext",
    "adapt_legacy_multiturn_record",
    "score_sample",
    "score_sample_v2",
    "validate_record_binding",
]
