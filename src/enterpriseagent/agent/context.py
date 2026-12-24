"""有限的结构化多轮条件继承与指代解析（不修改可信身份）。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from enterpriseagent.schemas.agent import AgentStatus
from enterpriseagent.tools.business import UserContext

_EMPLOYEE_ID = re.compile(r"(?<![A-Za-z0-9])(E\d{4})(?![A-Za-z0-9])")
_EXPENSE_ID = re.compile(r"(?<![A-Za-z0-9])(EXP-\d{4})(?![A-Za-z0-9])")
_LEAVE_ID = re.compile(r"(?<![A-Za-z0-9])(L\d{4})(?![A-Za-z0-9])")
_YEAR = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
_JOB_LEVEL = re.compile(r"(?<![A-Za-z0-9])(P[1-8])(?![A-Za-z0-9])")
_ORDINAL = re.compile(r"第\s*([一二三四五六七八九十\d]+)\s*(?:条|个|项|笔|份)")
_TRIP_NIGHTS = re.compile(
    r"(?<![第\d一二三四五六七八九十两])([0-9]{1,2}|[一二三四五六七八九十两]+)\s*晚"
)
_MIN_TRIP_NIGHTS = 1
_MAX_TRIP_NIGHTS = 30
_ACTUAL_JOB_LEVEL_REFERENCE = re.compile(r"实际职级|真实职级|我的职级|本人职级|自己的职级")
_CHINESE_DIGITS = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}
_CITIES = (
    "北京", "上海", "杭州", "深圳", "广州", "成都", "南京", "武汉", "苏州",
    "天津", "重庆", "西安", "青岛", "厦门", "长沙", "郑州", "济南", "合肥",
    "福州", "昆明", "大连", "沈阳", "哈尔滨", "长春", "石家庄", "太原",
    "南昌", "贵阳", "南宁", "兰州", "海口", "银川", "西宁", "乌鲁木齐",
    "拉萨", "呼和浩特", "香港", "澳门", "台北",
)
_CITY_PATTERN = re.compile("|".join(re.escape(city) for city in _CITIES))
_FOLLOWUP_PATTERN = re.compile(
    r"(?:^|[，,]\s*)(?:那|如果|要是|换成|改为|改成)|呢[？?]?$|"
    r"第[一二三四五六七八九十\d]+(?:条|个|项|笔|份)|这个|该条|这条|那条|上述"
)
_PROFILE_SUBJECT = re.compile(
    r"实际职级|真实职级|我的职级|本人职级|自己的职级|职级|部门|姓名|名字|全名|"
    r"档案|个人信息|员工信息|员工资料|个人资料|邮箱|电话|手机号|入职|直属主管|"
    r"主管姓名|工号|full_name|profile"
)
_PROFILE_ASK = re.compile(
    r"是什么|是多少|是啥|查询|查一下|查查|告诉我|显示|列出|有哪些|多久|"
    r"什么时候|哪天|哪一天|几号"
)
_ORDINAL_VALUES = {
    "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


@dataclass
class ContextResolution:
    status: str
    resolved_query: str
    inherited_conditions: dict[str, Any] = field(default_factory=dict)
    updated_conditions: dict[str, Any] = field(default_factory=dict)
    conditions: dict[str, Any] = field(default_factory=dict)
    clarification: str | None = None


def _relative_year(token: str, current_date: date) -> int:
    if token in {"今年", "本年"}:
        return current_date.year
    if token in {"去年", "上一年"}:
        return current_date.year - 1
    return current_date.year - 2


def _parse_trip_nights(token: str) -> int | None:
    if token.isdigit():
        return int(token)
    if token in _CHINESE_DIGITS:
        return _CHINESE_DIGITS[token]
    if "十" in token:
        parts = token.split("十", 1)
        tens = _CHINESE_DIGITS.get(parts[0], 0) if parts[0] else 1
        ones = _CHINESE_DIGITS.get(parts[1], 0) if parts[1] else 0
        return tens * 10 + ones
    return None


def _extract_trip_nights(text: str) -> tuple[int | None, bool]:
    raw_matches = [match.group(1) for match in _TRIP_NIGHTS.finditer(text)]
    if not raw_matches:
        return None, False
    parsed = [_parse_trip_nights(token) for token in raw_matches]
    unique = {value for value in parsed if value is not None}
    if any(value is None for value in parsed) or len(unique) != 1:
        return None, True
    value = next(iter(unique))
    if not _MIN_TRIP_NIGHTS <= value <= _MAX_TRIP_NIGHTS:
        return None, True
    return value, False


def _is_accommodation_intent(intent: str | None) -> bool:
    return intent in {"accommodation_standard", "accommodation_total"}


def _extract_intent(question: str) -> str | None:
    text = question.strip()
    if any(word in text for word in ("审批", "审核", "批准金额")):
        return "approval_status"
    if any(word in text for word in ("年假", "请假", "病假", "事假", "假期", "休假")):
        if (
            "年假" in text
            and any(
                word in text
                for word in ("余额", "总额", "剩余", "已用", "核算", "多少", "几天", "还剩")
            )
        ) or any(word in text for word in ("余额", "总额", "剩余", "已用", "核算")):
            return "leave_balance"
        return "leave_records"
    if any(word in text for word in ("报销", "费用", "差旅费")) and any(
        word in text for word in ("记录", "列出", "最近", "汇总", "类别")
    ):
        return "expense_claims"
    has_accommodation_word = any(word in text for word in ("住宿", "酒店", "每晚"))
    has_trip_accommodation_cue = "出差" in text and any(
        word in text
        for word in ("住宿", "酒店", "每晚", "报销", "上限", "标准", "费用", "多少钱", "多少", "计算")
    )
    has_level_reimbursement_cue = bool(
        _JOB_LEVEL.search(text) or _ACTUAL_JOB_LEVEL_REFERENCE.search(text)
    ) and any(word in text for word in ("报销", "住宿", "酒店", "每晚")) and any(
        word in text for word in ("上限", "标准", "多少钱", "最多", "多少")
    )
    if (
        has_accommodation_word
        or has_trip_accommodation_cue
        or has_level_reimbursement_cue
    ):
        total_cues = (
            "总上限", "总金额", "总报销", "总费用", "合计", "总计", "总共",
            "最多能报销", "最多报销", "报销多少钱", "能报销多少", "可报销多少",
            "最高能报销", "多少钱",
        )
        has_nights = bool(_TRIP_NIGHTS.search(text))
        if (
            any(cue in text for cue in total_cues)
            or (
                has_nights
                and "每晚" not in text
                and any(
                    word in text
                    for word in ("计算", "报销", "上限", "多少")
                )
            )
        ):
            return "accommodation_total"
        return "accommodation_standard"
    if any(word in text for word in ("报销", "费用", "差旅费")):
        return "expense_status"
    if any(word in text for word in ("制度", "政策", "规定", "流程", "标准", "规则")):
        return "knowledge"
    if _PROFILE_SUBJECT.search(text) and _PROFILE_ASK.search(text):
        return "employee_profile"
    return None


def _extract_conditions(
    question: str,
    user: UserContext,
    current_date: date,
) -> tuple[dict[str, Any], list[str]]:
    text = question.strip()
    conditions: dict[str, Any] = {}
    conflicts: list[str] = []

    employee_ids = list(dict.fromkeys(_EMPLOYEE_ID.findall(text)))
    if len(employee_ids) > 1:
        conflicts.append("员工编号")
    elif employee_ids:
        conditions["target_employee_id"] = employee_ids[0]
    elif any(token in text for token in ("我", "本人", "自己", "我的")):
        conditions["target_employee_id"] = "self"

    years = list(dict.fromkeys(int(value) for value in _YEAR.findall(text)))
    relative = [
        _relative_year(token, current_date)
        for token in ("今年", "本年", "去年", "上一年", "前年")
        if token in text
    ]
    years = list(dict.fromkeys([*years, *relative]))
    if len(years) > 1:
        conflicts.append("年份")
    elif years:
        conditions["year"] = years[0]

    levels = list(dict.fromkeys(_JOB_LEVEL.findall(text)))
    if len(levels) > 1:
        conflicts.append("职级")
    elif levels:
        conditions["job_level"] = levels[0]
        conditions["job_level_source"] = "user_hypothesis"
    elif _ACTUAL_JOB_LEVEL_REFERENCE.search(text):
        conditions["job_level_reference"] = "actual"

    trip_nights, nights_conflict = _extract_trip_nights(text)
    if nights_conflict:
        conflicts.append("住宿晚数")
    elif trip_nights is not None:
        conditions["trip_nights"] = trip_nights

    cities = list(dict.fromkeys(_CITY_PATTERN.findall(text)))
    if len(cities) > 1:
        conflicts.append("城市")
    elif cities:
        conditions["city"] = cities[0]

    expense_ids = list(dict.fromkeys(_EXPENSE_ID.findall(text)))
    if len(expense_ids) > 1:
        conflicts.append("报销编号")
    elif expense_ids:
        conditions["expense_id"] = expense_ids[0]

    leave_ids = list(dict.fromkeys(_LEAVE_ID.findall(text)))
    if len(leave_ids) > 1:
        conflicts.append("请假编号")
    elif leave_ids:
        conditions["leave_id"] = leave_ids[0]

    intent = _extract_intent(text)
    if intent is not None:
        conditions["intent"] = intent
    return conditions, conflicts


def _ordinal_value(token: str) -> int | None:
    if token.isdigit():
        value = int(token)
        return value if value > 0 else None
    if token in _ORDINAL_VALUES:
        return _ORDINAL_VALUES[token]
    if len(token) == 2 and token[0] == "十" and token[1] in _ORDINAL_VALUES:
        return 10 + _ORDINAL_VALUES[token[1]]
    return None


def _record_list(
    prior_business_evidence: list[dict[str, Any]],
    question: str,
) -> tuple[list[Any], str] | None:
    preferred = None
    if any(word in question for word in ("审批", "报销", "费用")):
        preferred = "get_expense_claims"
    elif any(word in question for word in ("请假", "休假", "病假", "事假")):
        preferred = "get_leave_records"
    candidates: list[tuple[list[Any], str]] = []
    for evidence in reversed(prior_business_evidence):
        if not isinstance(evidence, dict):
            continue
        if evidence.get("status") != AgentStatus.SUCCESS.value:
            continue
        tool_name = str(evidence.get("tool_name") or "")
        result = evidence.get("result")
        if tool_name not in {"get_expense_claims", "get_leave_records"}:
            continue
        if not isinstance(result, list) or not result:
            continue
        candidates.append((result, tool_name))
    for result, tool_name in candidates:
        if preferred is None or tool_name == preferred:
            return result, tool_name
    return candidates[0] if candidates else None


def _resolve_ordinal(
    question: str,
    prior_business_evidence: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    match = _ORDINAL.search(question)
    if match is None:
        return None, None, None
    index = _ordinal_value(match.group(1))
    source = _record_list(prior_business_evidence, question)
    if index is None or source is None:
        return None, "missing_record_list", "无法确定您指代的是哪一条记录，请明确记录编号或重新列出记录。"
    rows, tool_name = source
    if index > len(rows):
        return None, "record_index_out_of_range", "无法确定您指代的是哪一条记录，请核对记录序号或明确记录编号。"
    row = rows[index - 1]
    if not isinstance(row, dict):
        return None, "record_missing_id", "无法确定该记录的业务编号，请明确记录编号。"
    id_field = "expense_id" if tool_name == "get_expense_claims" else "leave_id"
    record_id = row.get(id_field)
    if not isinstance(record_id, str) or not record_id:
        return None, "record_missing_id", "无法确定该记录的业务编号，请明确记录编号。"
    condition_key = "expense_id" if tool_name == "get_expense_claims" else "leave_id"
    return {condition_key: record_id}, None, None


def _is_followup_question(question: str) -> bool:
    text = question.strip()
    if _ORDINAL.search(text):
        return True
    return bool(_FOLLOWUP_PATTERN.search(text))

def _target_text(conditions: dict[str, Any]) -> str:
    target = conditions.get("target_employee_id")
    if target == "self" or target is None:
        return "我"
    return str(target)


def _accommodation_subject(conditions: dict[str, Any]) -> str:
    target = conditions.get("target_employee_id")
    if conditions.get("job_level_reference") == "actual":
        if target and target != "self":
            return f"根据员工{target}的实际职级，"
        return "根据我的实际职级，"
    level = conditions.get("job_level")
    if level:
        return f"{level}员工"
    if target in (None, "self"):
        return "根据我的实际职级，"
    return f"员工{target}" if target else ""


def _build_resolved_query(question: str, conditions: dict[str, Any]) -> str:
    intent = conditions.get("intent")
    target = _target_text(conditions)
    year = conditions.get("year")
    year_text = f"{year}年" if isinstance(year, int) else ""
    if intent == "approval_status" and conditions.get("expense_id"):
        return f"查询报销 {conditions['expense_id']} 的审批结果和审批意见是什么？"
    if intent == "approval_status" and conditions.get("leave_id"):
        return f"查询请假记录 {conditions['leave_id']} 的审批状态。"
    if intent == "leave_balance":
        return f"查询{target}{year_text}的年假余额是多少？".strip()
    if intent == "leave_records":
        return f"查询{target}{year_text}的请假记录。".strip()
    if intent == "expense_claims":
        return f"查询{target}的报销记录。".strip()
    city = conditions.get("city")
    level = conditions.get("job_level")
    nights = conditions.get("trip_nights")
    if _is_accommodation_intent(intent) or city or level:
        subject = _accommodation_subject(conditions)
        trip = ""
        if city:
            trip = f"去{city}出差"
        elif "出差" in question:
            trip = "出差"
        if isinstance(nights, int):
            trip += f"{nights}晚"
        if intent == "accommodation_total":
            prefix = subject + trip
            if prefix:
                return f"{prefix}，计算住宿报销总上限是多少？"
            return "计算住宿报销总上限是多少？"
        prefix = subject + (trip if trip else "")
        if subject or trip:
            return f"{prefix}，每晚住宿报销上限是多少？"
    return question.strip()


def _reconstruct_from_history(
    history: list[dict[str, str] | Any],
    user_context: UserContext,
    current_date: date,
) -> dict[str, Any]:
    conditions: dict[str, Any] = {}
    for message in history:
        role = getattr(message, "role", None)
        if getattr(role, "value", role) != "user":
            continue
        content = getattr(message, "content", "")
        if not isinstance(content, str):
            continue
        extracted, conflicts = _extract_conditions(content, user_context, current_date)
        if conflicts:
            continue
        if extracted:
            conditions = _merge_conditions(conditions, extracted, [], content)
    return conditions


def _allowed_context_keys(intent: str | None) -> set[str] | None:
    """按当前意图限定可继承的历史条件范围；未识别意图时保留既有上下文。"""

    if intent is None:
        return None
    if _is_accommodation_intent(intent) or intent == "knowledge":
        return {
            "target_employee_id",
            "job_level",
            "job_level_source",
            "job_level_reference",
            "city",
            "trip_nights",
            "intent",
        }
    if intent in {"leave_balance", "leave_records"}:
        return {"target_employee_id", "year", "intent"}
    if intent == "approval_status":
        return {"target_employee_id", "expense_id", "leave_id", "intent"}
    if intent == "expense_claims":
        return {"target_employee_id", "intent"}
    if intent == "employee_profile":
        return {"target_employee_id", "intent"}
    return {"target_employee_id", "intent"}


def _is_condition_continuation(
    prior_intent: str | None,
    current: dict[str, Any],
) -> bool:
    """当前轮未显式给出任务意图，但只修改了既有任务条件时继续沿用该任务。"""

    if prior_intent is None:
        return False
    condition_keys = set(current) - {"target_employee_id"}
    task_condition_keys = {
        "city",
        "trip_nights",
        "job_level",
        "job_level_source",
        "job_level_reference",
        "year",
        "expense_id",
        "leave_id",
    }
    if not condition_keys & task_condition_keys:
        return False
    allowed = _allowed_context_keys(prior_intent)
    if allowed is None:
        return True
    return condition_keys <= allowed


def _accommodation_clarification(conditions: dict[str, Any]) -> str | None:
    if conditions.get("intent") != "accommodation_total":
        return None
    nights_missing = not isinstance(conditions.get("trip_nights"), int)
    city_missing = not conditions.get("city")
    if nights_missing and city_missing:
        return "计算住宿总上限需要明确出差城市和住宿晚数（1-30晚），请补充。"
    if nights_missing:
        return "计算住宿总上限需要明确住宿晚数（1-30晚），请补充。"
    if city_missing:
        return "计算住宿总上限需要明确出差城市，请补充。"
    return None


def _merge_conditions(
    prior: dict[str, Any],
    current: dict[str, Any],
    inherited: list[str] | None = None,
    question: str = "",
) -> dict[str, Any]:
    _ = inherited
    followup = _is_followup_question(question)
    current_intent = current.get("intent")
    prior_intent = prior.get("intent")
    continuation = _is_condition_continuation(prior_intent, current)
    if current_intent is None and not (followup or continuation):
        merged: dict[str, Any] = {}
        effective_intent = None
    else:
        effective_intent = current_intent or prior_intent
        allowed = _allowed_context_keys(effective_intent)
        if allowed is None:
            merged = dict(prior)
        else:
            merged = {
                key: value for key, value in prior.items() if key in allowed
            }
    for key, value in current.items():
        merged[key] = value
    if current_intent is None and (followup or continuation) and prior_intent is not None:
        merged["intent"] = prior_intent
    elif current_intent is None and not (followup or continuation):
        merged.pop("intent", None)
    # 显式实际职级与假设职级互斥，避免冲突条件继续传播。
    if current.get("job_level_reference") == "actual":
        merged.pop("job_level", None)
        merged.pop("job_level_source", None)
    elif current.get("job_level"):
        merged.pop("job_level_reference", None)
    return merged


def resolve_context(
    *,
    question: str,
    history: list[Any] | None,
    prior_business_evidence: list[dict[str, Any]] | None,
    user: UserContext,
    current_date: date,
    prior_context: dict[str, Any] | None = None,
) -> ContextResolution:
    """解析有限条件继承与指代；无法确定时返回澄清而不是猜测。"""

    text = question.strip()
    prior = dict(prior_context or {})
    if not prior and history:
        prior = _reconstruct_from_history(history, user, current_date)

    current, conflicts = _extract_conditions(text, user, current_date)
    if conflicts:
        if "住宿晚数" in conflicts:
            message = "住宿晚数需为 1-30 晚，请明确后重试。"
        else:
            message = f"检测到条件冲突或信息不明确（{'、'.join(conflicts)}），请明确后重试。"
        return ContextResolution(
            status="clarification_required",
            resolved_query=text,
            inherited_conditions={},
            updated_conditions=current,
            conditions=prior,
            clarification=message,
        )

    ordinal_conditions, ordinal_error, ordinal_message = _resolve_ordinal(
        text, list(prior_business_evidence or [])
    )
    if ordinal_error:
        return ContextResolution(
            status="clarification_required",
            resolved_query=text,
            inherited_conditions={},
            updated_conditions=current,
            conditions=prior,
            clarification=ordinal_message,
        )
    if ordinal_conditions:
        current.update(ordinal_conditions)

    followup = _is_followup_question(text)
    has_pronoun = bool(re.search(r"(?:这|那|该|上述)(?:条|个|笔|份|记录)|它", text))
    if followup and not prior and not history and not ordinal_conditions:
        specific = _accommodation_clarification(current)
        return ContextResolution(
            status="clarification_required",
            resolved_query=text,
            inherited_conditions={},
            updated_conditions=current,
            conditions=dict(current) if specific else {},
            clarification=specific
            or "当前问题缺少必要的上下文条件，请补充完整问题或记录信息。",
        )
    if has_pronoun and not any(
        key in current for key in ("expense_id", "leave_id", "target_employee_id")
    ) and not ordinal_conditions:
        return ContextResolution(
            status="clarification_required",
            resolved_query=text,
            inherited_conditions={},
            updated_conditions=current,
            conditions=prior,
            clarification="无法确定您指代的具体记录，请明确业务记录编号或序号。",
        )

    if not prior and not history:
        conditions = dict(current)
        clarification = _accommodation_clarification(conditions)
        if clarification:
            return ContextResolution(
                status="clarification_required",
                resolved_query=text,
                inherited_conditions={},
                updated_conditions=conditions,
                conditions=conditions,
                clarification=clarification,
            )
        if conditions:
            return ContextResolution(
                status="resolved",
                resolved_query=text,
                inherited_conditions={},
                updated_conditions=conditions,
                conditions=conditions,
            )
        return ContextResolution(
            status="no_context",
            resolved_query=text,
            inherited_conditions={},
            updated_conditions={},
            conditions={},
        )

    inherited_candidates = {
        key: value
        for key, value in prior.items()
        if key not in current
    }
    conditions = _merge_conditions(prior, current, question=text)
    inherited_conditions = {
        key: value
        for key, value in inherited_candidates.items()
        if conditions.get(key) == value
    }
    updated_conditions = dict(current)
    clarification = _accommodation_clarification(conditions)
    if clarification:
        return ContextResolution(
            status="clarification_required",
            resolved_query=text,
            inherited_conditions=inherited_conditions,
            updated_conditions=updated_conditions,
            conditions=conditions,
            clarification=clarification,
        )
    if not followup and conditions == current and current and not inherited_conditions:
        resolved_query = text
    else:
        resolved_query = _build_resolved_query(text, conditions)
    return ContextResolution(
        status="resolved",
        resolved_query=resolved_query,
        inherited_conditions=inherited_conditions,
        updated_conditions=updated_conditions,
        conditions=conditions,
    )
