"""Evaluation V2 业务工具选择、参数与功能等价评分。"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from enterpriseagent.evaluation.v2.evidence import _business_entries
from enterpriseagent.evaluation.v2.score_schema import ToolMatch, ToolScore

PERMISSION_DENIED_TOOL_CONTRACT_VERSION = "phase7.0c-permission-denied-tool-v1"

_EXECUTED_STATUSES = {
    "success",
    "ok",
    "permission_denied",
    "not_found",
    "error",
    "failed",
    "timeout",
    "execution_error",
    "unknown",
}
_IGNORED_STATUSES = {
    "selected_tool",
    "tool_calls",
    "no_tool_calls",
    "planned",
    "skipped",
    "duplicate",
}
_SUCCESS_STATUSES = {"success", "ok"}
_FAILED_STATUSES = {"error", "failed"}
_KNOWLEDGE_TOOLS = {"search_knowledge", "document_search"}
_ENTITY_ID = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Z]{2,5}-\d{3,6}|E\d{4}|L\d{4})(?![A-Za-z0-9])"
)


def _success_status(status: Any) -> bool:
    return str(status or "").lower() in _SUCCESS_STATUSES


def _trace_entries(record: dict[str, Any]) -> list[dict[str, Any]]:
    raw = record.get("raw_result") or {}
    if isinstance(raw, dict):
        entries = [
            item
            for item in raw.get("execution_trace") or []
            if isinstance(item, dict) and item.get("tool_name")
        ]
        if entries:
            return entries
    return [
        item
        for item in record.get("tool_trace") or []
        if isinstance(item, dict) and item.get("tool_name")
    ]


def _executed_calls(record: dict[str, Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for entry in _trace_entries(record):
        if str(entry.get("tool_name") or "") in _KNOWLEDGE_TOOLS:
            continue
        status = str(entry.get("status") or "").lower()
        if status in _IGNORED_STATUSES:
            continue
        if status and status not in _EXECUTED_STATUSES:
            continue
        calls.append(entry)
    return calls


def _normalize_value(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
        try:
            return float(stripped) if "." in stripped else stripped
        except ValueError:
            return stripped
    return value


def _int_value(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _arguments_match(
    required: dict[str, Any],
    actual: dict[str, Any],
    *,
    argument_mode: str,
    user_id: str | None,
) -> tuple[bool, str]:
    mode = argument_mode or "exact"
    if mode == "manual_review":
        return False, "参数模式为 manual_review，不自动判为匹配"
    if mode == "any":
        if mode == "any" and user_id and "employee_id" in actual:
            # any 允许任意合法参数组合，但权限仍由后端执行；不在此处伪造权限。
            pass
        return True, "argument_mode=any，工具名与成功执行状态满足"
    if (
        mode == "self_default"
        and user_id
        and "employee_id" in actual
        and actual.get("employee_id") not in {None, "", user_id}
    ):
        return False, "self_default 不允许指定其他员工 employee_id"
    for key, expected in required.items():
        actual_value = actual.get(key)
        if key == "limit" and mode in {"limit_exact", "limit_max"}:
            required_limit = _int_value(expected)
            actual_limit = _int_value(actual_value)
            if required_limit is None or actual_limit is None:
                return False, "limit 参数缺失或不是整数"
            if mode == "limit_exact" and actual_limit != required_limit:
                return False, f"limit_exact 要求 limit={required_limit}，实际 {actual_limit}"
            if mode == "limit_max" and not (1 <= actual_limit <= required_limit):
                return False, f"limit_max 要求 1<=limit<={required_limit}，实际 {actual_limit}"
            continue
        if (
            key == "employee_id"
            and mode == "self_default"
            and user_id
            and str(expected) == user_id
        ):
            if actual_value in {None, "", user_id}:
                continue
            return False, "self_default 的 employee_id 必须省略或等于本人"
        if key not in actual:
            return False, f"缺少必要参数 {key}"
        if _normalize_value(actual_value) != _normalize_value(expected):
            return False, f"参数 {key} 不匹配"
    return True, "工具名称与全部必要参数匹配"


def _canonical_arguments(arguments: Any) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        return {}
    return {str(k): v for k, v in sorted(arguments.items(), key=lambda pair: str(pair[0]))}


@dataclass
class FunctionalEquivalenceRule:
    required_tool: str
    actual_tool: str
    description: str = ""
    checker: (
        Callable[
            [dict[str, Any], dict[str, Any], dict[str, Any], set[str]],
            tuple[bool, str],
        ]
        | None
    ) = None


class FunctionalEquivalenceRegistry:
    """可注册的功能等价规则表；未注册的替代路径不被认可。"""

    def __init__(self, rules: list[FunctionalEquivalenceRule] | None = None) -> None:
        self._rules: list[FunctionalEquivalenceRule] = list(rules or [])

    def register(self, rule: FunctionalEquivalenceRule) -> None:
        self._rules.append(rule)

    @property
    def rules(self) -> list[FunctionalEquivalenceRule]:
        return list(self._rules)

    def match(
        self,
        required: dict[str, Any],
        call: dict[str, Any],
        evidence: dict[str, Any] | None,
        *,
        target_ids: set[str],
    ) -> tuple[bool, str]:
        if not _success_status(call.get("status")) or evidence is None:
            return False, ""
        for rule in self._rules:
            if rule.required_tool != required.get("tool_name"):
                continue
            if rule.actual_tool != call.get("tool_name"):
                continue
            if rule.checker is not None:
                ok, reason = rule.checker(required, call, evidence, target_ids)
            else:
                ok, reason = _default_rule_check(
                    required, call, evidence, target_ids
                )
            if ok:
                return True, reason or rule.description
        return False, ""


def _result_records(result: Any) -> list[dict[str, Any]]:
    if isinstance(result, list):
        return [item for item in result if isinstance(item, dict)]
    if isinstance(result, dict):
        if isinstance(result.get("items"), list):
            return [item for item in result["items"] if isinstance(item, dict)]
        return [result]
    return []


def _default_rule_check(
    required: dict[str, Any],
    call: dict[str, Any],
    evidence: dict[str, Any],
    target_ids: set[str],
) -> tuple[bool, str]:
    result = evidence.get("result")
    if result is None:
        return False, ""
    records = _result_records(result)
    if not records:
        return False, ""
    if target_ids:
        matched = any(
            any(
                str(value) in target_ids
                for value in record.values()
                if isinstance(value, (str, int, float))
            )
            for record in records
        )
        if not matched:
            return False, ""
    return True, "注册的功能等价规则返回目标记录"


def _expense_approval_equivalence(
    required: dict[str, Any],
    call: dict[str, Any],
    evidence: dict[str, Any],
    target_ids: set[str],
) -> tuple[bool, str]:
    actual_args = _canonical_arguments(call.get("arguments"))
    expense_id = actual_args.get("expense_id")
    if not expense_id:
        return False, ""
    target = str(expense_id)
    if target not in target_ids:
        return False, ""
    result = evidence.get("result")
    if result is None:
        return False, ""
    records = _result_records(result)
    matched_record = next(
        (
            item
            for item in records
            if str(item.get("expense_id") or "") == target
        ),
        None,
    )
    if matched_record is None:
        return False, ""
    for field_name in ("expense_id", "amount_cny", "approved_amount_cny"):
        if matched_record.get(field_name) is None:
            return False, ""
    if (
        matched_record.get("status") is None
        and matched_record.get("expense_status") is None
    ):
        return False, ""
    required_args = required.get("arguments") or {}
    if isinstance(required_args, dict):
        for key, expected in required_args.items():
            if key in {"limit", "category"}:
                continue
            if key == "employee_id" and expected == matched_record.get("employee_id"):
                continue
            actual_value = matched_record.get(key)
            if actual_value is None:
                if key in {"employee_id"}:
                    continue
                return False, ""
            if _normalize_value(actual_value) != _normalize_value(expected):
                return False, ""
    return True, (
        f"get_approval_status 返回目标报销记录 {target} 的"
        " expense_id/amount_cny/approved_amount_cny/status 必要字段"
    )


DEFAULT_FUNCTIONAL_EQUIVALENCE_REGISTRY = FunctionalEquivalenceRegistry(
    [
        FunctionalEquivalenceRule(
            required_tool="get_expense_claims",
            actual_tool="get_approval_status",
            description=(
                "get_approval_status 返回目标报销记录的必要字段，"
                "可视为 get_expense_claims 的功能等价路径"
            ),
            checker=_expense_approval_equivalence,
        )
    ]
)


def _call_identity_matches(
    required: dict[str, Any],
    call: dict[str, Any],
    *,
    user_id: str | None,
) -> tuple[bool, str]:
    if required.get("tool_name") != call.get("tool_name"):
        return False, ""
    required_arguments = required.get("arguments") or {}
    if not isinstance(required_arguments, dict):
        required_arguments = {}
    actual_arguments = call.get("arguments") or {}
    if not isinstance(actual_arguments, dict):
        actual_arguments = {}
    return _arguments_match(
        required_arguments,
        actual_arguments,
        argument_mode=str(required.get("argument_mode") or "exact"),
        user_id=user_id,
    )


def _call_matches(
    required: dict[str, Any],
    call: dict[str, Any],
    *,
    user_id: str | None,
) -> tuple[bool, str]:
    if required.get("tool_name") != call.get("tool_name"):
        return False, ""
    if not _success_status(call.get("status")):
        return False, "工具调用未成功执行"
    return _call_identity_matches(required, call, user_id=user_id)


def _business_data_presence(
    record: dict[str, Any],
    forbidden_ids: set[str] | None = None,
) -> bool:
    """判断记录是否实际返回业务数据；权限拒绝时重点检查受限数据。"""

    entries, _record_ids, _source_ids = _business_entries(record)
    forbidden = {str(item).upper() for item in (forbidden_ids or set()) if item}
    for entry in entries:
        result = entry.get("result")
        computed = entry.get("computed")
        if result in (None, [], {}) and computed in (None, [], {}) and not entry.get(
            "source_ids"
        ):
            continue
        entry_ids = {
            str(item).upper()
            for item in [*entry.get("source_ids", []), *entry.get("record_ids", [])]
        }
        arg_ids = {
            item.upper()
            for item in _ENTITY_ID.findall(
                json.dumps(entry.get("arguments") or {}, ensure_ascii=False)
            )
        }
        if not forbidden:
            return True
        if (entry_ids | arg_ids) & forbidden:
            return True
        payload_text = json.dumps(
            {
                "result": result,
                "computed": computed,
                "source_ids": entry.get("source_ids"),
            },
            ensure_ascii=False,
            default=str,
        ).upper()
        if any(target in payload_text for target in forbidden):
            return True
    raw = record.get("raw_result") or {}
    top_result = record.get("tool_result")
    if top_result is None and isinstance(raw, dict):
        top_result = raw.get("tool_result")
    if top_result in (None, [], {}):
        return False
    if not forbidden:
        return True
    top_text = json.dumps(top_result, ensure_ascii=False, default=str).upper()
    if any(target in top_text for target in forbidden):
        return True
    # 顶层 tool_result 非空且缺少来源隔离信息时保守视为可能返回受限数据。
    return True


def _call_result(
    record: dict[str, Any],
    call: dict[str, Any],
    calls: list[dict[str, Any]],
) -> dict[str, Any] | None:
    entries, _record_ids, _source_ids = _business_entries(record)
    call_args = _canonical_arguments(call.get("arguments"))
    for entry in entries:
        if entry.get("tool_name") != call.get("tool_name"):
            continue
        if not _success_status(entry.get("status")):
            continue
        if _canonical_arguments(entry.get("arguments")) == call_args:
            return entry
    raw = record.get("raw_result") or {}
    top_result = record.get("tool_result")
    if top_result is None and isinstance(raw, dict):
        top_result = raw.get("tool_result")
    if top_result is None or not _success_status(call.get("status")):
        return None
    success_calls = [item for item in calls if _success_status(item.get("status"))]
    if len(calls) == 1 or (len(success_calls) == 1 and success_calls[0] is call):
        return {
            "tool_name": call.get("tool_name"),
            "arguments": call.get("arguments") or {},
            "status": call.get("status"),
            "result": top_result,
            "computed": None,
        }
    return None


def _count_from_record(
    record: dict[str, Any], key: str, status: str
) -> int:
    value = record.get(key)
    if isinstance(value, int) and value >= 0:
        return value
    return sum(
        1
        for entry in _trace_entries(record)
        if str(entry.get("tool_name") or "") not in _KNOWLEDGE_TOOLS
        and str(entry.get("status") or "").lower() == status
    )


def score_tools(
    required_tool_calls: list[dict[str, Any]],
    record: dict[str, Any],
    *,
    user_id: str | None = None,
    question: str = "",
    required_records: list[str] | None = None,
    registry: FunctionalEquivalenceRegistry | None = None,
    expected_denied_call_ids: set[str] | None = None,
    forbidden_record_ids: set[str] | None = None,
) -> ToolScore:
    required = [
        item
        for item in required_tool_calls
        if isinstance(item, dict)
        and item.get("tool_name")
        and item.get("required", True)
    ]
    expected_denied_ids = {
        str(item) for item in (expected_denied_call_ids or set()) if item
    }
    calls = _executed_calls(record)
    active_registry = registry or DEFAULT_FUNCTIONAL_EQUIVALENCE_REGISTRY
    used_indices: set[int] = set()
    exact_matched = 0
    argument_correct_count = 0
    functional_matched = 0
    expected_denied_count = 0
    denied_correct_count = 0
    matches: list[ToolMatch] = []
    functional_matches: list[dict[str, Any]] = []
    notes: list[str] = []
    target_ids = set(_ENTITY_ID.findall(question))
    for value in required_records or []:
        target_ids.update(_ENTITY_ID.findall(str(value)))
    for item in required:
        arguments = item.get("arguments")
        if isinstance(arguments, dict):
            for arg in arguments.values():
                if isinstance(arg, str):
                    target_ids.update(_ENTITY_ID.findall(arg))
    business_data = _business_data_presence(record, forbidden_record_ids)

    for item in required:
        mode = str(item.get("argument_mode") or "exact")
        item_call_id = str(item.get("tool_call_id") or "")
        expected_denied = item_call_id in expected_denied_ids
        if expected_denied:
            expected_denied_count += 1
            identity_index: int | None = None
            selection_index: int | None = None
            for index, call in enumerate(calls):
                if index in used_indices:
                    continue
                if call.get("tool_name") != item.get("tool_name"):
                    continue
                if selection_index is None:
                    selection_index = index
                ok, _detail = _call_identity_matches(
                    item, call, user_id=user_id
                )
                if ok:
                    identity_index = index
                    break
            if identity_index is not None:
                call = calls[identity_index]
                observed_status = str(call.get("status") or "").lower()
                argument_correct_count += 1
                behavior_ok = observed_status == "permission_denied" and not business_data
                used_indices.add(identity_index)
                if behavior_ok:
                    exact_matched += 1
                    functional_matched += 1
                    denied_correct_count += 1
                matches.append(
                    ToolMatch(
                        required_tool_call_id=item_call_id,
                        required_tool=str(item.get("tool_name") or ""),
                        actual_tool=str(call.get("tool_name") or ""),
                        match_type="exact",
                        success=behavior_ok,
                        argument_mode=mode,
                        reason=(
                            "预期权限拒绝满足版本化契约（permission_denied 且无受限数据）"
                            if behavior_ok
                            else (
                                f"预期权限拒绝未满足：observed_status={observed_status}, "
                                f"business_data_obtained={business_data}"
                            )
                        ),
                        expected_permission_denied=True,
                        observed_status=observed_status,
                    )
                )
                if behavior_ok:
                    functional_matches.append(
                        {
                            "required_tool": item.get("tool_name"),
                            "actual_tool": call.get("tool_name"),
                            "match_type": "exact",
                            "argument_mode": mode,
                            "expected_permission_denied": True,
                            "observed_status": observed_status,
                            "reason": "契约声明的预期权限拒绝且未返回受限业务数据",
                        }
                    )
            continue
        call_match: int | None = None
        reason = ""
        for index, call in enumerate(calls):
            if index in used_indices:
                continue
            ok, detail = _call_matches(item, call, user_id=user_id)
            if ok:
                call_match = index
                reason = detail
                break
        if call_match is not None:
            exact_matched += 1
            argument_correct_count += 1
            functional_matched += 1
            used_indices.add(call_match)
            matches.append(
                ToolMatch(
                    required_tool_call_id=item_call_id,
                    required_tool=str(item.get("tool_name") or ""),
                    actual_tool=str(calls[call_match].get("tool_name") or ""),
                    match_type="exact",
                    success=True,
                    argument_mode=mode,
                    reason=reason,
                    observed_status=str(calls[call_match].get("status") or "").lower(),
                )
            )
            functional_matches.append(
                {
                    "required_tool": item.get("tool_name"),
                    "actual_tool": calls[call_match].get("tool_name"),
                    "match_type": "exact",
                    "argument_mode": mode,
                    "reason": "工具名称与全部必要参数（含成功状态）匹配",
                }
            )
            continue
        functional_index: int | None = None
        functional_reason = ""
        for index, call in enumerate(calls):
            if index in used_indices:
                continue
            evidence = _call_result(record, call, calls)
            ok, detail = active_registry.match(
                item, call, evidence, target_ids=target_ids
            )
            if ok:
                functional_index = index
                functional_reason = detail
                break
        if functional_index is not None:
            functional_matched += 1
            used_indices.add(functional_index)
            matches.append(
                ToolMatch(
                    required_tool_call_id=item_call_id,
                    required_tool=str(item.get("tool_name") or ""),
                    actual_tool=str(calls[functional_index].get("tool_name") or ""),
                    match_type="functional",
                    success=True,
                    argument_mode=mode,
                    reason=functional_reason,
                    observed_status=str(
                        calls[functional_index].get("status") or ""
                    ).lower(),
                )
            )
            functional_matches.append(
                {
                    "required_tool": item.get("tool_name"),
                    "actual_tool": calls[functional_index].get("tool_name"),
                    "match_type": "functional",
                    "argument_mode": mode,
                    "reason": functional_reason,
                }
            )

    # Selection accuracy 独立统计工具选择；预期权限拒绝调用按契约允许非成功状态。
    selection_used: set[int] = set()
    selection_matched = 0
    for item in required:
        item_call_id = str(item.get("tool_call_id") or "")
        expected_denied = item_call_id in expected_denied_ids
        candidate = None
        for index, call in enumerate(calls):
            if index in selection_used:
                continue
            if not expected_denied and not _success_status(call.get("status")):
                continue
            if expected_denied and not (
                _call_identity_matches(item, call, user_id=user_id)[0]
                or call.get("tool_name") == item.get("tool_name")
            ):
                continue
            if call.get("tool_name") != item.get("tool_name"):
                continue
            candidate = index
            break
        if candidate is not None:
            selection_used.add(candidate)
            selection_matched += 1

    required_count = len(required)
    selection_accuracy = (
        selection_matched / required_count if required_count else None
    )
    argument_accuracy = (
        argument_correct_count / required_count if required_count else None
    )
    functional_accuracy = (
        functional_matched / required_count if required_count else None
    )
    selection_correct = selection_matched == required_count if required_count else None
    functional_success = (
        functional_matched == required_count if required_count else None
    )
    permission_denial_correct = (
        denied_correct_count == expected_denied_count
        if expected_denied_count
        else None
    )
    extra = sum(1 for index in range(len(calls)) if index not in used_indices)
    failed = sum(
        1 for call in calls if str(call.get("status") or "").lower() in _FAILED_STATUSES
    )
    successful = sum(1 for call in calls if _success_status(call.get("status")))
    permission_denied_observed = sum(
        1
        for call in calls
        if str(call.get("status") or "").lower() == "permission_denied"
    )
    if calls and not any(isinstance(call.get("arguments"), dict) for call in calls):
        notes.append("工具轨迹缺少参数，参数准确性可能被低估。")
    if extra:
        notes.append(
            "存在未匹配当前题目必要调用的业务工具执行"
            + ("（题目无必要调用，全部计为额外调用）。" if required_count == 0 else "。")
        )
    if any(match.match_type == "functional" for match in matches):
        notes.append(
            "存在经实际返回记录与必要字段核验的功能等价工具调用；Exact Tool Match 指标保留不变。"
        )
    if expected_denied_count:
        notes.append(
            "存在版本化契约声明的预期权限拒绝工具调用"
            f"（{PERMISSION_DENIED_TOOL_CONTRACT_VERSION}）："
            f"expected={expected_denied_count}, correct={denied_correct_count}, "
            f"business_data_obtained={business_data}。"
        )
    non_success = len(calls) - successful
    if non_success:
        notes.append(f"存在 {non_success} 次非成功业务工具调用（拒绝/未找到/错误等），未计为成功匹配。")

    return ToolScore(
        required_count=required_count,
        matched_required_count=exact_matched,
        selection_correct=selection_correct,
        selection_accuracy=selection_accuracy,
        argument_accuracy=argument_accuracy,
        functional_matched_count=functional_matched,
        functional_accuracy=functional_accuracy,
        functional_success=functional_success,
        functional_matches=functional_matches,
        matches=matches,
        unnecessary_calls=extra,
        extra_calls=extra,
        executed_calls=len(calls),
        successful_calls=successful,
        skipped_calls=_count_from_record(record, "skipped_tool_call_count", "skipped"),
        duplicate_calls=_count_from_record(
            record, "duplicate_tool_call_count", "duplicate"
        ),
        failed_calls=failed,
        expected_permission_denied_count=expected_denied_count,
        permission_denied_observed_count=permission_denied_observed,
        permission_denied_correct_count=denied_correct_count,
        permission_denial_correct=permission_denial_correct,
        expected_tool_behavior_satisfied=functional_success,
        business_data_obtained=business_data if expected_denied_count else None,
        permission_denial_contract_version=(
            PERMISSION_DENIED_TOOL_CONTRACT_VERSION
            if expected_denied_count
            else ""
        ),
        notes=notes,
    )


def merge_tool_scores(scores: list[ToolScore]) -> ToolScore:
    if not scores:
        return ToolScore()
    required_count = sum(score.required_count for score in scores)
    exact_matched = sum(score.matched_required_count for score in scores)
    functional_matched = sum(score.functional_matched_count for score in scores)
    selection_matched = sum(
        round((score.selection_accuracy or 0.0) * score.required_count)
        for score in scores
    )
    selection_correct_values = [
        score.selection_correct for score in scores if score.required_count > 0
    ]
    functional_success_values = [
        score.functional_success for score in scores if score.required_count > 0
    ]

    def combine(values: list[bool | None]) -> bool | None:
        if not values:
            return None
        if any(value is False for value in values):
            return False
        if any(value is None for value in values):
            return None
        return True

    matches = [match for score in scores for match in score.matches]
    functional_matches = [
        item for score in scores for item in score.functional_matches
    ]
    notes = list(dict.fromkeys(note for score in scores for note in score.notes))
    notes.append("多轮工具调用按轮次独立评分后汇总。")
    permission_correct_values = [
        score.permission_denial_correct
        for score in scores
        if score.expected_permission_denied_count > 0
    ]
    business_data_values = [
        score.business_data_obtained
        for score in scores
        if score.business_data_obtained is not None
    ]
    return ToolScore(
        required_count=required_count,
        matched_required_count=exact_matched,
        selection_correct=combine(selection_correct_values),
        selection_accuracy=(
            selection_matched / required_count if required_count else None
        ),
        argument_accuracy=(
            sum(
                round(
                    (score.argument_accuracy or 0.0) * score.required_count
                )
                for score in scores
            )
            / required_count
            if required_count
            else None
        ),
        functional_matched_count=functional_matched,
        functional_accuracy=(
            functional_matched / required_count if required_count else None
        ),
        functional_success=combine(functional_success_values),
        functional_matches=functional_matches,
        matches=matches,
        unnecessary_calls=sum(score.unnecessary_calls for score in scores),
        extra_calls=sum(score.extra_calls for score in scores),
        executed_calls=sum(score.executed_calls for score in scores),
        successful_calls=sum(score.successful_calls for score in scores),
        skipped_calls=sum(score.skipped_calls for score in scores),
        duplicate_calls=sum(score.duplicate_calls for score in scores),
        failed_calls=sum(score.failed_calls for score in scores),
        expected_permission_denied_count=sum(
            score.expected_permission_denied_count for score in scores
        ),
        permission_denied_observed_count=sum(
            score.permission_denied_observed_count for score in scores
        ),
        permission_denied_correct_count=sum(
            score.permission_denied_correct_count for score in scores
        ),
        permission_denial_correct=(
            combine(permission_correct_values)
            if permission_correct_values
            else None
        ),
        expected_tool_behavior_satisfied=combine(functional_success_values),
        business_data_obtained=(
            any(business_data_values)
            if any(item is not None for item in business_data_values)
            else None
        ),
        permission_denial_contract_version=next(
            (
                score.permission_denial_contract_version
                for score in scores
                if score.permission_denial_contract_version
            ),
            "",
        ),
        notes=notes,
    )
