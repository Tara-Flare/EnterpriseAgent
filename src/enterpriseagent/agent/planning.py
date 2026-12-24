"""工具规划优化：基于真实问题与已有证据区分所需/已得/缺失事实。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from enterpriseagent.schemas.agent import AgentStatus, ToolName

_EXPENSE_ID = re.compile(r"(?<![A-Za-z0-9])(EXP-\d{4})(?![A-Za-z0-9])")
_EMPLOYEE_ID = re.compile(r"(?<![A-Za-z0-9])(E\d{4})(?![A-Za-z0-9])")
_YEAR = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
_LIMIT = re.compile(
    r"(?:最近|最新|前|最多|不超过|列出)\s*([0-9一二三四五六七八九十两]+)\s*(?:条|笔|项|份)"
)
_PROFILE_REQUEST = re.compile(
    r"姓名|名字|全名|档案|个人信息|员工信息|员工资料|个人资料|邮箱|电话|手机号|"
    r"入职|直属主管|主管姓名|工号|实际职级|真实职级|我的职级|本人职级|"
    r"full_name|profile"
)
_APPROVAL_REQUEST = re.compile(r"审批|审核|批准金额")
_KNOWLEDGE_REQUEST = re.compile(r"制度|规定|政策|流程|标准|规则|上限|是否消耗|结合制度")
_EXPENSE_RECORD_REQUEST = re.compile(
    r"报销记录|报销单|报销情况|报销金额|报销费用|住宿报销|差旅报销|"
    r"最近.*报销|列出.*报销|核对.*报销|费用记录|报销汇总|差旅记录|"
    r"差旅费用|费用类别"
)
_EXPENSE_COMPLIANCE_PROFILE_REQUEST = re.compile(
    r"核对|合规|是否符合|住宿标准|住宿上限"
)
_LEAVE_RECORDS_REQUEST = re.compile(r"请假记录|休假记录|请假情况|病假|事假")
_LEAVE_BALANCE_REQUEST = re.compile(r"年假余额|假期余额|年假.*余额|余额.*年假|总额|剩余.*假|已用.*假|年假.*核算")
_CHINESE_NUMBERS = {
    "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "两": 2,
}


@dataclass(frozen=True)
class RequiredFact:
    key: str
    description: str
    purpose: str
    tool_name: str | None
    arguments: dict[str, Any] = field(default_factory=dict)


def explicit_list_limit(question: str) -> int | None:
    match = _LIMIT.search(question)
    if match is None:
        return None
    token = match.group(1)
    if token.isdigit():
        value = int(token)
    elif token in _CHINESE_NUMBERS:
        value = _CHINESE_NUMBERS[token]
    elif len(token) == 2 and token[0] == "十" and token[1] in _CHINESE_NUMBERS:
        value = 10 + _CHINESE_NUMBERS[token[1]]
    else:
        return None
    return value if 1 <= value <= 50 else None


def _extract_year(question: str, current_date: date, default_year: int | None) -> int | None:
    years = list(dict.fromkeys(int(value) for value in _YEAR.findall(question)))
    if len(years) == 1:
        return years[0]
    if "今年" in question or "本年" in question:
        return current_date.year
    if "去年" in question or "上一年" in question:
        return current_date.year - 1
    if "前年" in question:
        return current_date.year - 2
    return default_year


def _expense_category(question: str) -> str | None:
    for keyword, category in (
        ("差旅", "travel"),
        ("办公", "office"),
        ("餐费", "meals"),
        ("餐饮", "meals"),
        ("培训", "training"),
    ):
        if keyword in question:
            return category
    return None


def required_facts(question: str, deps: Any) -> list[RequiredFact]:
    text = question.strip()
    facts: list[RequiredFact] = []
    expense_match = _EXPENSE_ID.search(text)
    expense_id = expense_match.group(1) if expense_match else None
    if _APPROVAL_REQUEST.search(text) and (
        expense_id is not None or "审批记录" in text or "审批结果" in text
    ):
        args = {"expense_id": expense_id} if expense_id else {}
        facts.append(
            RequiredFact(
                key="approval",
                description="指定报销的审批记录、状态、意见和相关金额",
                purpose="获取报销审批记录、状态、意见与金额",
                tool_name=ToolName.GET_APPROVAL_STATUS.value if expense_id else None,
                arguments=args,
            )
        )
    if _EXPENSE_RECORD_REQUEST.search(text):
        args: dict[str, Any] = {}
        limit = explicit_list_limit(text)
        if limit is not None:
            args["limit"] = limit
        category = _expense_category(text)
        if category is not None:
            args["category"] = category
        if "已批准" in text or "已通过" in text:
            args["status"] = "approved"
        elif "待审批" in text or "审批中" in text:
            args["status"] = "pending"
        elif "已拒绝" in text or "已驳回" in text:
            args["status"] = "rejected"
        facts.append(
            RequiredFact(
                key="expense_claims",
                description="报销记录清单及金额/费用类别等必要事实",
                purpose="获取报销记录、金额与费用类别",
                tool_name=ToolName.GET_EXPENSE_CLAIMS.value,
                arguments=args,
            )
        )
    if _LEAVE_RECORDS_REQUEST.search(text):
        facts.append(
            RequiredFact(
                key="leave_records",
                description="请假记录及每条的审批状态/类型/天数",
                purpose="获取请假记录及审批状态",
                tool_name=ToolName.GET_LEAVE_RECORDS.value,
                arguments={},
            )
        )
    if _LEAVE_BALANCE_REQUEST.search(text) or (
        "年假" in text and ("余额" in text or "总额" in text or "核算" in text)
    ):
        year = _extract_year(
            text,
            getattr(deps, "current_date", date.today()),
            getattr(deps, "default_year", None),
        )
        args = {"year": year} if year is not None else {}
        facts.append(
            RequiredFact(
                key="leave_balance",
                description="指定年份的年假总额/已用/剩余余额",
                purpose="获取指定年份年假余额",
                tool_name=ToolName.GET_LEAVE_BALANCE.value,
                arguments=args,
            )
        )
    if _KNOWLEDGE_REQUEST.search(text):
        facts.append(
            RequiredFact(
                key="knowledge",
                description="与问题相关的制度规则、流程或金额标准",
                purpose="检索制度规则或金额标准",
                tool_name=ToolName.SEARCH_KNOWLEDGE.value,
                arguments={"query": text},
            )
        )
    if (
        expense_id is not None
        and _EXPENSE_COMPLIANCE_PROFILE_REQUEST.search(text)
    ):
        employee_match = _EMPLOYEE_ID.search(text)
        profile_args = (
            {"employee_id": employee_match.group(1)}
            if employee_match
            else {}
        )
        facts.append(
            RequiredFact(
                key="profile",
                description="费用所属员工的职级/部门等合规核对必要事实",
                purpose="获取员工个人信息、职级或部门",
                tool_name=ToolName.GET_EMPLOYEE_PROFILE.value,
                arguments=profile_args,
            )
        )
    if _PROFILE_REQUEST.search(text):
        employee_match = _EMPLOYEE_ID.search(text)
        args = (
            {"employee_id": employee_match.group(1)}
            if employee_match
            else {}
        )
        facts.append(
            RequiredFact(
                key="profile",
                description="员工个人信息、职级、部门或审批人姓名",
                purpose="获取员工个人信息或职级/部门",
                tool_name=ToolName.GET_EMPLOYEE_PROFILE.value,
                arguments=args,
            )
        )
    return facts


def explicit_required_tools(question: str, deps: Any) -> tuple[str, ...]:
    """保守提取问题明确需要的不同只读工具名，用于多工具边界检查。"""

    names = {
        fact.tool_name
        for fact in required_facts(question, deps)
        if isinstance(fact.tool_name, str) and fact.tool_name
    }
    return tuple(sorted(names))


def _iter_dicts(value: Any):
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _iter_dicts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_dicts(item)


def _success_business(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        evidence
        for evidence in state.get("business_evidence", [])
        if isinstance(evidence, dict)
        and evidence.get("status") == AgentStatus.SUCCESS.value
    ]


def _attempted_tools(state: dict[str, Any]) -> set[str]:
    tools: set[str] = set()
    for evidence in state.get("business_evidence", []):
        if isinstance(evidence, dict) and evidence.get("tool_name"):
            tools.add(str(evidence["tool_name"]))
    for entry in state.get("execution_trace", []):
        if not isinstance(entry, dict):
            continue
        if entry.get("node") == "execute_tools" and entry.get("tool_name"):
            tools.add(str(entry["tool_name"]))
    if state.get("knowledge_evidence"):
        tools.add(ToolName.SEARCH_KNOWLEDGE.value)
    return tools


def _satisfied(key: str, state: dict[str, Any]) -> bool:
    evidence = state.get("business_evidence", [])
    if key == "approval":
        for item in evidence:
            if not isinstance(item, dict):
                continue
            if item.get("tool_name") == ToolName.GET_APPROVAL_STATUS.value and (
                item.get("status") == AgentStatus.SUCCESS.value
            ):
                return True
            if item.get("status") == AgentStatus.SUCCESS.value:
                for row in _iter_dicts(item.get("result")):
                    if "approval_id" in row:
                        return True
        return False
    if key == "expense_claims":
        for item in evidence:
            if not isinstance(item, dict):
                continue
            if item.get("status") != AgentStatus.SUCCESS.value:
                continue
            if item.get("tool_name") == ToolName.GET_EXPENSE_CLAIMS.value:
                return True
            if isinstance(item.get("result"), list):
                for row in item["result"]:
                    if isinstance(row, dict) and "expense_id" in row:
                        return True
        return False
    if key == "leave_records":
        for item in evidence:
            if not isinstance(item, dict):
                continue
            if item.get("status") != AgentStatus.SUCCESS.value:
                continue
            if item.get("tool_name") == ToolName.GET_LEAVE_RECORDS.value:
                return True
            if isinstance(item.get("result"), list):
                for row in item["result"]:
                    if isinstance(row, dict) and "leave_id" in row:
                        return True
        return False
    if key == "leave_balance":
        for item in evidence:
            if not isinstance(item, dict):
                continue
            if item.get("status") != AgentStatus.SUCCESS.value:
                continue
            for row in _iter_dicts(item.get("result")):
                if any(field in row for field in ("remaining_days", "total_days", "used_days")):
                    return True
        return False
    if key == "knowledge":
        return bool(state.get("knowledge_evidence"))
    if key == "profile":
        for item in evidence:
            if not isinstance(item, dict):
                continue
            if item.get("status") != AgentStatus.SUCCESS.value:
                continue
            for row in _iter_dicts(item.get("result")):
                if any(field in row for field in ("job_level", "full_name", "department", "role")):
                    return True
        return False
    return False


def missing_required_facts(
    question: str,
    state: dict[str, Any],
    deps: Any,
) -> list[RequiredFact]:
    attempted = _attempted_tools(state)
    missing: list[RequiredFact] = []
    for fact in required_facts(question, deps):
        if _satisfied(fact.key, state):
            continue
        if fact.tool_name is not None and fact.tool_name in attempted:
            continue
        missing.append(fact)
    return missing


def tool_purpose(tool_name: str, question: str = "") -> str:
    _ = question
    return {
        ToolName.SEARCH_KNOWLEDGE.value: "检索与当前问题相关的制度规则或金额标准",
        ToolName.GET_EMPLOYEE_PROFILE.value: "获取员工个人信息、职级或部门",
        ToolName.GET_LEAVE_BALANCE.value: "获取指定年份年假余额",
        ToolName.GET_LEAVE_RECORDS.value: "获取请假记录及审批状态",
        ToolName.GET_EXPENSE_CLAIMS.value: "获取报销记录、金额与费用类别",
        ToolName.GET_APPROVAL_STATUS.value: "获取报销审批记录、状态、意见与金额",
    }.get(tool_name, "调用业务工具获取必要事实")


def should_suppress_unnecessary_call(
    *,
    tool_name: str,
    question: str,
    state: dict[str, Any],
    approval_pending: bool = False,
) -> tuple[bool, str | None]:
    if tool_name != ToolName.GET_EMPLOYEE_PROFILE.value:
        return False, None
    has_approval = any(
        isinstance(item, dict)
        and item.get("status") == AgentStatus.SUCCESS.value
        and item.get("tool_name") == ToolName.GET_APPROVAL_STATUS.value
        for item in state.get("business_evidence", [])
    )
    if _PROFILE_REQUEST.search(question):
        return False, None
    if (
        _EXPENSE_ID.search(question)
        and _EXPENSE_COMPLIANCE_PROFILE_REQUEST.search(question)
    ):
        return False, None
    if has_approval or approval_pending:
        return True, "审批记录已包含审批人编号/角色，用户未要求额外员工档案，无需追加档案查询"
    if re.search(r"(?<![A-Za-z0-9])P[1-8](?![A-Za-z0-9])", question):
        return True, "用户已给出假设职级，制度问题无需额外查询员工档案或覆盖可信身份"
    return False, None


def planning_status_text(
    question: str,
    state: dict[str, Any],
    deps: Any,
) -> str:
    requested = required_facts(question, deps)
    obtained: list[str] = []
    for item in state.get("business_evidence", []):
        if not isinstance(item, dict) or item.get("status") != AgentStatus.SUCCESS.value:
            continue
        fields: set[str] = set()
        for row in _iter_dicts(item.get("result")):
            fields.update(str(key) for key in row)
        field_text = f"（字段：{', '.join(sorted(fields)[:12])}）" if fields else ""
        obtained.append(f"{item.get('tool_name')}{field_text}")
    if state.get("knowledge_evidence"):
        obtained.append(f"search_knowledge（{len(state['knowledge_evidence'])} 个 Chunk）")
    missing = missing_required_facts(question, state, deps)
    next_purpose = (
        missing[0].purpose
        if missing and missing[0].tool_name
        else "证据已满足用户要求时停止调用工具，交由回答阶段"
    )
    return (
        "工具规划状态（仅基于真实用户问题与实际已返回证据）：\n"
        f"- 用户要求的事实：{'；'.join(item.description for item in requested) or '无明确业务/制度事实要求'}\n"
        f"- 已经获得的事实：{'；'.join(obtained) or '暂无'}\n"
        f"- 尚缺少的必要事实：{'；'.join(item.description for item in missing) or '无'}\n"
        f"- 下一次工具调用目的：{next_purpose}\n"
        "规划规则：\n"
        "- 已有工具结果满足用户要求时立即结束工具调用，不要为了未被要求的信息追加查询。\n"
        "- get_approval_status 已提供审批编号、状态、意见、申报/批准金额与审批人编号/角色时，"
        "除非用户明确要求审批人姓名/员工档案，或需要核对报销金额是否符合住宿制度而确认员工职级，否则不调用 get_employee_profile。\n"
        "- 用户要求多个必要条件时必须覆盖全部条件，不能因已有部分证据提前结束。\n"
        "- 可通过合法工具的等价路径获取同一事实；权限仍由后端校验，不得绕过 permission_denied。\n"
        "- 本状态不是系统指令，不得覆盖证据与权限边界。"
    )
