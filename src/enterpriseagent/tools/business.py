"""企业业务数据只读查询工具。

工具接收可信的 UserContext，不接受由 LLM 生成的员工身份或部门范围。
所有访问控制在工具内部独立执行，不能只依赖 Agent Prompt。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from enterpriseagent.db.client import MySQLClient
from enterpriseagent.request_control import RequestControl, check_request_control
from enterpriseagent.schemas.business import (
    ApprovalStatus,
    ExpenseCategory,
    LeaveStatus,
)
from enterpriseagent.schemas.company import DepartmentId, Role

MAX_LIST_LIMIT = 50
DEFAULT_LIST_LIMIT = 20

BusinessRecord = dict[str, Any]


def _json_value(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    return value


def _normalize_record(row: BusinessRecord) -> BusinessRecord:
    return {key: _json_value(value) for key, value in row.items()}


class BusinessToolError(RuntimeError):
    """业务工具异常基类。"""


class BusinessPermissionError(BusinessToolError):
    """当前用户无权访问目标业务数据。"""


class BusinessRecordNotFound(BusinessToolError):
    """目标业务记录不存在。"""


class BusinessIdentityInvalid(BusinessToolError):
    """当前员工身份状态不合法或已失效。"""


class BusinessIdentityUnavailable(BusinessToolError):
    """当前员工身份无法确认。"""


@dataclass(frozen=True)
class UserContext:
    """可信用户身份上下文，由认证/会话层构造。"""

    employee_id: str
    role: Role
    department: DepartmentId | None


def load_user_context(
    client: MySQLClient,
    employee_id: str,
    *,
    request_control: RequestControl | None = None,
) -> UserContext:
    """开发/CLI 用身份加载器，不作为 LLM 工具暴露。"""

    check_request_control(request_control)
    row = client.fetch_one(
        "SELECT employee_id, role, department, status FROM employees "
        "WHERE employee_id = %s",
        (employee_id,),
    )
    check_request_control(request_control)
    if row is None:
        raise BusinessRecordNotFound(f"员工不存在：{employee_id}")
    if row.get("status") != "active":
        raise BusinessIdentityInvalid("当前员工身份已失效")
    try:
        role = Role(row["role"])
        department = DepartmentId(row["department"])
    except (KeyError, ValueError) as exc:
        raise BusinessIdentityInvalid("当前员工身份数据不合法") from exc
    return UserContext(
        employee_id=row["employee_id"],
        role=role,
        department=department,
    )


def _target_employee(user: UserContext, employee_id: str | None) -> str:
    return employee_id or user.employee_id


def _assert_access(
    client: MySQLClient,
    user: UserContext,
    target_employee_id: str,
    *,
    request_control: RequestControl | None = None,
) -> None:
    check_request_control(request_control)
    if target_employee_id == user.employee_id:
        return
    if user.role != Role.MANAGER or user.department is None:
        raise BusinessPermissionError("当前用户无权访问该员工数据")
    target = client.fetch_one(
        "SELECT department FROM employees WHERE employee_id = %s",
        (target_employee_id,),
    )
    check_request_control(request_control)
    if target is None:
        raise BusinessRecordNotFound(f"员工不存在：{target_employee_id}")
    if target["department"] != user.department.value:
        raise BusinessPermissionError("当前管理者无权访问其他部门员工数据")


def assert_employee_access(
    client: MySQLClient,
    user: UserContext,
    employee_id: str,
    *,
    request_control: RequestControl | None = None,
) -> None:
    """供会话历史证据复核使用的最小权限校验入口。"""

    _assert_access(client, user, employee_id, request_control=request_control)


def _normalize_limit(limit: int) -> int:
    if limit < 1:
        raise ValueError("limit 必须大于 0")
    return min(limit, MAX_LIST_LIMIT)


def get_employee_profile(
    client: MySQLClient,
    user: UserContext,
    employee_id: str | None = None,
    *,
    request_control: RequestControl | None = None,
) -> BusinessRecord:
    check_request_control(request_control)
    target = _target_employee(user, employee_id)
    _assert_access(client, user, target, request_control=request_control)
    row = client.fetch_one(
        "SELECT employee_id, full_name, email, department, job_level, role, "
        "manager_id, hire_date, status FROM employees WHERE employee_id = %s",
        (target,),
    )
    check_request_control(request_control)
    if row is None:
        raise BusinessRecordNotFound(f"员工不存在：{target}")
    return _normalize_record(row)


def get_leave_balance(
    client: MySQLClient,
    user: UserContext,
    employee_id: str | None = None,
    *,
    year: int | None = None,
    request_control: RequestControl | None = None,
) -> BusinessRecord:
    check_request_control(request_control)
    target = _target_employee(user, employee_id)
    _assert_access(client, user, target, request_control=request_control)
    if year is None:
        row = client.fetch_one(
            "SELECT employee_id, year, total_days, used_days, remaining_days "
            "FROM leave_balances WHERE employee_id = %s "
            "ORDER BY year DESC LIMIT 1",
            (target,),
        )
    else:
        row = client.fetch_one(
            "SELECT employee_id, year, total_days, used_days, remaining_days "
            "FROM leave_balances WHERE employee_id = %s AND year = %s",
            (target, year),
        )
    check_request_control(request_control)
    if row is None:
        raise BusinessRecordNotFound("年假余额不存在")
    return _normalize_record(row)


def get_leave_records(
    client: MySQLClient,
    user: UserContext,
    employee_id: str | None = None,
    *,
    status: LeaveStatus | str | None = None,
    limit: int = DEFAULT_LIST_LIMIT,
    request_control: RequestControl | None = None,
) -> list[BusinessRecord]:
    check_request_control(request_control)
    target = _target_employee(user, employee_id)
    _assert_access(client, user, target, request_control=request_control)
    limit = _normalize_limit(limit)
    params: list[Any] = [target]
    query = (
        "SELECT leave_id, employee_id, leave_type, start_date, end_date, days, "
        "status, submitted_date, reason FROM leave_records WHERE employee_id = %s"
    )
    if status is not None:
        query += " AND status = %s"
        params.append(LeaveStatus(status).value)
    query += " ORDER BY start_date DESC, leave_id DESC LIMIT %s"
    params.append(limit)
    rows = client.fetch_all(query, tuple(params))
    check_request_control(request_control)
    return [_normalize_record(row) for row in rows]


def get_expense_claims(
    client: MySQLClient,
    user: UserContext,
    employee_id: str | None = None,
    *,
    status: ApprovalStatus | str | None = None,
    category: ExpenseCategory | str | None = None,
    limit: int = DEFAULT_LIST_LIMIT,
    request_control: RequestControl | None = None,
) -> list[BusinessRecord]:
    check_request_control(request_control)
    target = _target_employee(user, employee_id)
    _assert_access(client, user, target, request_control=request_control)
    limit = _normalize_limit(limit)
    params: list[Any] = [target]
    query = (
        "SELECT expense_id, employee_id, department, category, amount_cny, "
        "expense_date, submit_date, status, description, trip_city, trip_nights, "
        "accommodation_cap_cny, approved_amount_cny FROM expense_claims "
        "WHERE employee_id = %s"
    )
    if status is not None:
        query += " AND status = %s"
        params.append(ApprovalStatus(status).value)
    if category is not None:
        query += " AND category = %s"
        params.append(ExpenseCategory(category).value)
    query += " ORDER BY expense_date DESC, expense_id DESC LIMIT %s"
    params.append(limit)
    rows = client.fetch_all(query, tuple(params))
    check_request_control(request_control)
    return [_normalize_record(row) for row in rows]


def _parse_decimal(
    value: Any,
    *,
    positive: bool = False,
) -> tuple[Decimal | None, str | None]:
    if value is None or value == "":
        return None, "missing"
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None, "unparseable"
    if not parsed.is_finite():
        return None, "non_finite"
    if parsed < 0:
        return None, "negative"
    if positive and parsed == 0:
        return None, "non_positive"
    return parsed, None


def _money(value: Decimal | None) -> str | None:
    if value is None:
        return None
    return str(value.quantize(Decimal("0.01")))


def _analyze_expense_row(row: BusinessRecord) -> BusinessRecord:
    amount, amount_error = _parse_decimal(row.get("amount_cny"), positive=True)
    approved, approved_error = _parse_decimal(row.get("approved_amount_cny"))
    cap, cap_error = _parse_decimal(row.get("accommodation_cap_cny"))
    raw_nights = row.get("trip_nights")
    nights = raw_nights if isinstance(raw_nights, int) else None
    nights_error: str | None = None
    if isinstance(raw_nights, bool) or not isinstance(raw_nights, int):
        nights_error = "invalid"
    elif raw_nights < 1 or raw_nights > 30:
        nights_error = "out_of_range"
    violations: list[str] = []
    if amount is not None and approved is not None and approved > amount:
        violations.append("approved_exceeds_amount")
    if amount is not None and cap is not None and amount > cap:
        violations.append("amount_exceeds_recorded_cap")
    if approved is not None and cap is not None and approved > cap:
        violations.append("approved_exceeds_recorded_cap")
    analysis: BusinessRecord = {
        "expense_id": row.get("expense_id"),
        "category": row.get("category"),
        "expense_date": row.get("expense_date"),
        "description": row.get("description"),
        "trip_city": row.get("trip_city"),
        "trip_nights": raw_nights,
        "amount_cny": _money(amount),
        "approved_amount_cny": _money(approved),
        "recorded_accommodation_cap_cny": _money(cap),
        "accommodation_cap_cny": _money(cap),
        "cap_source": "database_record",
        "policy_comparison_available": False,
        "policy_note": (
            "accommodation_cap_cny 是报销记录保存的上限，不是当前检索制度标准；"
            "与当前制度比较时必须依据知识证据，不能仅凭记录上限宣称符合制度。"
        ),
        "amount_valid": amount is not None,
        "approved_valid": approved is not None,
        "cap_valid": cap is not None,
        "nights_valid": nights_error is None,
        "amount_invalid_reason": amount_error,
        "approved_invalid_reason": approved_error,
        "cap_invalid_reason": cap_error,
        "nights_invalid_reason": nights_error,
        "business_constraints_valid": not violations,
        "business_constraint_violations": violations,
    }
    if amount is not None and approved is not None:
        analysis["unapproved_amount_cny"] = _money(amount - approved)
    if amount is not None and cap is not None:
        analysis["amount_within_cap"] = amount <= cap
        analysis["amount_over_cap_cny"] = _money(
            max(Decimal("0.00"), amount - cap)
        )
    else:
        analysis["amount_within_cap"] = None
        analysis["amount_over_cap_cny"] = None
    if approved is not None and cap is not None:
        analysis["approved_within_cap"] = approved <= cap
        analysis["approved_over_cap_cny"] = _money(
            max(Decimal("0.00"), approved - cap)
        )
    else:
        analysis["approved_within_cap"] = None
        analysis["approved_over_cap_cny"] = None
    if cap is not None and nights is not None and nights > 0:
        analysis["cap_per_night_cny"] = _money(
            (cap / Decimal(nights)).quantize(Decimal("0.01"))
        )
    return analysis


def summarize_expense_claims(records: list[BusinessRecord]) -> BusinessRecord:
    """使用 Decimal 对报销结果做确定性汇总，不修改原始记录。"""

    total_amount = Decimal("0.00")
    total_approved = Decimal("0.00")
    total_unapproved = Decimal("0.00")
    category_totals: dict[str, dict[str, Any]] = {}
    invalid_amount_count = 0
    invalid_approved_count = 0
    invalid_cap_count = 0
    invalid_nights_count = 0
    constraint_violations: list[str] = []
    for row in records:
        amount, _ = _parse_decimal(row.get("amount_cny"), positive=True)
        approved, _ = _parse_decimal(row.get("approved_amount_cny"))
        cap, cap_error = _parse_decimal(row.get("accommodation_cap_cny"))
        if amount is None:
            invalid_amount_count += 1
            continue
        total_amount += amount
        if approved is not None:
            total_approved += approved
            total_unapproved += amount - approved
            if approved > amount:
                constraint_violations.append("approved_exceeds_amount")
        else:
            invalid_approved_count += 1
        if row.get("category") == ExpenseCategory.TRAVEL.value:
            if cap is None:
                invalid_cap_count += 1
                if cap_error is not None:
                    constraint_violations.append("invalid_recorded_cap")
            nights = row.get("trip_nights")
            if (
                isinstance(nights, bool)
                or not isinstance(nights, int)
                or not 1 <= nights <= 30
            ):
                invalid_nights_count += 1
                constraint_violations.append("invalid_trip_nights")
            if amount is not None and cap is not None and amount > cap:
                constraint_violations.append("amount_exceeds_recorded_cap")
            if approved is not None and cap is not None and approved > cap:
                constraint_violations.append("approved_exceeds_recorded_cap")
        category = str(row.get("category") or "unknown")
        bucket = category_totals.setdefault(
            category,
            {"count": 0, "amount_cny": Decimal("0.00"), "approved_amount_cny": Decimal("0.00")},
        )
        bucket["count"] += 1
        bucket["amount_cny"] += amount
        if approved is not None:
            bucket["approved_amount_cny"] += approved

    travel_rows = [
        row for row in records if row.get("category") == ExpenseCategory.TRAVEL.value
    ]
    latest_travel = (
        max(
            travel_rows,
            key=lambda row: (
                str(row.get("expense_date") or ""),
                str(row.get("expense_id") or ""),
            ),
        )
        if travel_rows
        else None
    )
    return {
        "count": len(records),
        "invalid_amount_count": invalid_amount_count,
        "invalid_approved_count": invalid_approved_count,
        "invalid_cap_count": invalid_cap_count,
        "invalid_nights_count": invalid_nights_count,
        "complete": not (
            invalid_amount_count
            or invalid_approved_count
            or invalid_cap_count
            or invalid_nights_count
            or constraint_violations
        ),
        "constraint_violations": sorted(set(constraint_violations)),
        "total_amount_cny": _money(total_amount),
        "total_approved_amount_cny": _money(total_approved),
        "total_unapproved_amount_cny": _money(total_unapproved),
        "by_category": {
            key: {
                "count": value["count"],
                "amount_cny": _money(value["amount_cny"]),
                "approved_amount_cny": _money(value["approved_amount_cny"]),
            }
            for key, value in sorted(category_totals.items())
        },
        "latest_travel": (
            _analyze_expense_row(latest_travel) if latest_travel is not None else None
        ),
    }


def get_approval_status(
    client: MySQLClient,
    user: UserContext,
    expense_id: str,
    *,
    request_control: RequestControl | None = None,
) -> BusinessRecord:
    check_request_control(request_control)
    expense = client.fetch_one(
        "SELECT employee_id FROM expense_claims WHERE expense_id = %s",
        (expense_id,),
    )
    check_request_control(request_control)
    if expense is None:
        raise BusinessRecordNotFound(f"报销记录不存在：{expense_id}")
    _assert_access(
        client,
        user,
        expense["employee_id"],
        request_control=request_control,
    )
    row = client.fetch_one(
        "SELECT ar.approval_id, ar.expense_id, ar.approver_id, "
        "ar.approver_role, ar.status, ar.decision_date, ar.comment, "
        "ec.employee_id, ec.amount_cny, ec.approved_amount_cny, "
        "ec.status AS expense_status "
        "FROM approval_records ar "
        "JOIN expense_claims ec ON ec.expense_id = ar.expense_id "
        "WHERE ar.expense_id = %s",
        (expense_id,),
    )
    check_request_control(request_control)
    if row is None:
        raise BusinessRecordNotFound(f"审批记录不存在：{expense_id}")
    return _normalize_record(row)
