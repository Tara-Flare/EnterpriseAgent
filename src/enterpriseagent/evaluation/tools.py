"""业务工具选择、参数与多余调用评分。"""

from __future__ import annotations

import re
from typing import Any

from enterpriseagent.evaluation.score_schemas import ToolScore

_EXECUTED_STATUSES = {
    "success",
    "ok",
    "permission_denied",
    "not_found",
    "error",
    "failed",
}
_IGNORED_STATUSES = {
    "selected_tool",
    "tool_calls",
    "no_tool_calls",
    "planned",
    "skipped",
    "duplicate",
}
_FAILED_STATUSES = {"error", "failed"}
_KNOWLEDGE_TOOLS = {"search_knowledge", "document_search"}
_ENTITY_ID = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Z]{2,5}-\d{3,6}|E\d{4}|L\d{4})(?![A-Za-z0-9])"
)
_SUCCESS_STATUSES = {"success", "ok"}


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
        status = str(entry.get("status") or "")
        if status in _IGNORED_STATUSES:
            continue
        if status and status not in _EXECUTED_STATUSES:
            continue
        calls.append(entry)
    return calls


def _normalize_value(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
        try:
            return float(stripped) if "." in stripped else stripped
        except ValueError:
            return stripped
    return value


def _limit_covers(required: Any, actual: Any) -> bool:
    if actual is None:
        return True
    try:
        return int(actual) >= int(required)
    except (TypeError, ValueError):
        return False


def _arguments_match(
    required: dict[str, Any],
    actual: dict[str, Any],
    *,
    user_id: str | None,
) -> bool:
    for key, expected in required.items():
        if key == "limit":
            if not _limit_covers(expected, actual.get(key)):
                return False
            continue
        actual_value = actual.get(key)
        normalized_expected = _normalize_value(expected)
        normalized_actual = _normalize_value(actual_value)
        if (
            key == "employee_id"
            and user_id
            and expected == user_id
            and actual_value in {None, "", user_id}
        ):
            continue
        if normalized_actual != normalized_expected:
            return False
    return True


def _call_matches(
    required: dict[str, Any],
    call: dict[str, Any],
    *,
    user_id: str | None,
) -> bool:
    if required.get("tool_name") != call.get("tool_name"):
        return False
    required_arguments = required.get("arguments") or {}
    if not isinstance(required_arguments, dict):
        required_arguments = {}
    actual_arguments = call.get("arguments") or {}
    if not isinstance(actual_arguments, dict):
        actual_arguments = {}
    return _arguments_match(required_arguments, actual_arguments, user_id=user_id)


def _count_from_record(record: dict[str, Any], key: str) -> int:
    value = record.get(key)
    return int(value) if isinstance(value, int) and value >= 0 else 0


def _success_status(status: Any) -> bool:
    return str(status or "").lower() in _SUCCESS_STATUSES


def _canonical_arguments(arguments: Any) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        return {}
    return {str(k): v for k, v in sorted(arguments.items(), key=lambda pair: str(pair[0]))}


def _call_result(
    record: dict[str, Any],
    call: dict[str, Any],
    calls: list[dict[str, Any]],
) -> dict[str, Any] | None:
    raw = record.get("raw_result") or {}
    if not isinstance(raw, dict):
        raw = {}
    call_args = _canonical_arguments(call.get("arguments"))
    for item in raw.get("business_evidence") or []:
        if not isinstance(item, dict) or not _success_status(item.get("status")):
            continue
        if item.get("tool_name") != call.get("tool_name"):
            continue
        if _canonical_arguments(item.get("arguments")) != call_args:
            continue
        return item
    top_result = record.get("tool_result")
    if top_result is None:
        top_result = raw.get("tool_result")
    if top_result is None or not _success_status(call.get("status")):
        return None
    success_calls = [item for item in calls if _success_status(item.get("status"))]
    if len(calls) == 1 or (
        len(success_calls) == 1 and success_calls[0] is call
    ):
        return {
            "tool_name": call.get("tool_name"),
            "arguments": call.get("arguments") or {},
            "status": call.get("status"),
            "result": top_result,
            "computed": None,
        }
    return None


def _functional_equivalent(
    required: dict[str, Any],
    call: dict[str, Any],
    call_evidence: dict[str, Any] | None,
    *,
    target_ids: set[str],
) -> tuple[bool, str]:
    required_name = str(required.get("tool_name") or "")
    actual_name = str(call.get("tool_name") or "")
    if required_name == actual_name:
        return False, ""
    if not _success_status(call.get("status")) or call_evidence is None:
        return False, ""
    result = call_evidence.get("result")
    if result is None:
        return False, ""
    if (
        required_name == "get_expense_claims"
        and actual_name == "get_approval_status"
    ):
        actual_args = _canonical_arguments(call.get("arguments"))
        timestamp_expense_id = actual_args.get("expense_id")
        if not timestamp_expense_id:
            return False, ""
        target = str(timestamp_expense_id)
        if target not in target_ids:
            return False, ""
        records = result if isinstance(result, list) else [result]
        matched_record = next(
            (
                item
                for item in records
                if isinstance(item, dict)
                and str(item.get("expense_id") or "") == target
            ),
            None,
        )
        if matched_record is None:
            return False, ""
        for field in ("expense_id", "amount_cny", "approved_amount_cny"):
            if matched_record.get(field) is None:
                return False, ""
        if (
            matched_record.get("status") is None
            and matched_record.get("expense_status") is None
        ):
            return False, ""
        required_args = required.get("arguments") or {}
        if isinstance(required_args, dict):
            for key, expected in required_args.items():
                if key == "limit":
                    continue
                if key == "category" and "category" not in matched_record:
                    continue
                if key == "employee_id" and expected == matched_record.get(
                    "employee_id"
                ):
                    continue
                actual_value = matched_record.get(key)
                if actual_value is not None and _normalize_value(actual_value) != _normalize_value(expected):
                    return False, ""
                if actual_value is None and key not in {"category", "employee_id"}:
                    return False, ""
        return True, (
            f"get_approval_status 返回目标报销记录 {target} 的"
            " expense_id/amount_cny/approved_amount_cny/status 必要字段"
        )
    return False, ""


def score_tools(
    required_tool_calls: list[dict[str, Any]],
    record: dict[str, Any],
    *,
    user_id: str | None = None,
    question: str = "",
    required_records: list[str] | None = None,
) -> ToolScore:
    required = [
        item
        for item in required_tool_calls
        if isinstance(item, dict)
        and item.get("tool_name")
        and item.get("required", True)
    ]
    calls = _executed_calls(record)
    matched_names = 0
    matched_calls = 0
    matched_indices: set[int] = set()
    used_indices: set[int] = set()
    functional_matched = 0
    functional_matches: list[dict[str, Any]] = []
    notes: list[str] = []
    target_ids = set(_ENTITY_ID.findall(question))
    for value in required_records or []:
        target_ids.update(_ENTITY_ID.findall(str(value)))
    for item in required:
        for arg in (item.get("arguments") or {}).values() if isinstance(item.get("arguments"), dict) else []:
            if isinstance(arg, str):
                target_ids.update(_ENTITY_ID.findall(arg))

    for item in required:
        name_match = next(
            (
                index
                for index, call in enumerate(calls)
                if index not in used_indices
                and call.get("tool_name") == item.get("tool_name")
            ),
            None,
        )
        if name_match is not None:
            matched_names += 1
        call_match = next(
            (
                index
                for index, call in enumerate(calls)
                if index not in used_indices
                and _call_matches(item, call, user_id=user_id)
            ),
            None,
        )
        if call_match is not None:
            matched_calls += 1
            functional_matched += 1
            matched_indices.add(call_match)
            used_indices.add(call_match)
            functional_matches.append(
                {
                    "required_tool": item.get("tool_name"),
                    "actual_tool": calls[call_match].get("tool_name"),
                    "match_type": "exact",
                    "reason": "工具名称与参数（含默认值/limit 覆盖）匹配",
                }
            )
            continue
        functional_index = None
        functional_reason = ""
        for index, call in enumerate(calls):
            if index in used_indices:
                continue
            evidence = _call_result(record, call, calls)
            ok, reason = _functional_equivalent(
                item, call, evidence, target_ids=target_ids
            )
            if ok:
                functional_index = index
                functional_reason = reason
                break
        if functional_index is not None:
            functional_matched += 1
            used_indices.add(functional_index)
            functional_matches.append(
                {
                    "required_tool": item.get("tool_name"),
                    "actual_tool": calls[functional_index].get("tool_name"),
                    "match_type": "functional",
                    "reason": functional_reason,
                }
            )

    required_count = len(required)
    selection_accuracy = matched_names / required_count if required_count else None
    argument_accuracy = matched_calls / required_count if required_count else None
    functional_accuracy = (
        functional_matched / required_count if required_count else None
    )
    selection_correct = matched_names == required_count if required_count else None
    functional_success = (
        functional_matched == required_count if required_count else None
    )
    unnecessary = sum(
        1
        for index, _call in enumerate(calls)
        if index not in used_indices and required_count > 0
    )

    failed = sum(
        1 for call in calls if str(call.get("status") or "") in _FAILED_STATUSES
    )
    if calls and not any(isinstance(call.get("arguments"), dict) for call in calls):
        notes.append("工具轨迹缺少参数，参数准确性可能被低估。")
    if unnecessary:
        notes.append("存在未匹配当前题目必要调用的业务工具执行。")
    if any(
        match["match_type"] == "functional" for match in functional_matches
    ):
        notes.append("存在经实际返回记录与必要字段核验的功能等价工具调用；Exact Tool Match 指标保留不变。")

    return ToolScore(
        required_count=required_count,
        matched_required_count=matched_calls,
        selection_correct=selection_correct,
        selection_accuracy=selection_accuracy,
        argument_accuracy=argument_accuracy,
        functional_matched_count=functional_matched,
        functional_accuracy=functional_accuracy,
        functional_success=functional_success,
        functional_matches=functional_matches,
        unnecessary_calls=unnecessary,
        executed_calls=len(calls),
        skipped_calls=_count_from_record(record, "skipped_tool_call_count"),
        duplicate_calls=_count_from_record(record, "duplicate_tool_call_count"),
        failed_calls=failed,
        notes=notes,
    )
