"""结构化业务数据一致性校验。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal

from enterpriseagent.data_generation.business_data import BALANCE_YEAR
from enterpriseagent.schemas.business import (
    ApprovalStatus,
    BusinessDataset,
    ExpenseCategory,
    LeaveStatus,
    LeaveType,
)
from enterpriseagent.schemas.company import CompanyConfig, Role


@dataclass(frozen=True)
class BusinessIssue:
    """单条业务数据问题。"""

    code: str
    record_id: str
    message: str


@dataclass
class BusinessValidationReport:
    """业务数据校验结果。"""

    counts: dict[str, int]
    issues: list[BusinessIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


def _add(
    issues: list[BusinessIssue],
    code: str,
    record_id: str,
    message: str,
) -> None:
    issues.append(BusinessIssue(code=code, record_id=record_id, message=message))


def _level_group_id(company: CompanyConfig, job_level: str) -> str | None:
    for group in company.job_level_groups:
        if job_level in group.levels:
            return group.id
    return None


def validate_business_data(
    dataset: BusinessDataset,
    company: CompanyConfig,
) -> BusinessValidationReport:
    """校验业务数据的主外键、余额、金额、日期和审批状态。"""

    issues: list[BusinessIssue] = []
    employee_map = {employee.employee_id: employee for employee in dataset.employees}
    expense_map = {expense.expense_id: expense for expense in dataset.expense_claims}
    approval_map = {approval.expense_id: approval for approval in dataset.approvals}
    balance_map = {balance.employee_id: balance for balance in dataset.leave_balances}

    dept_counts = Counter(employee.department.value for employee in dataset.employees)
    for department in company.departments:
        if dept_counts[department.id.value] != department.employee_count:
            _add(
                issues,
                "employee.department_count",
                department.id.value,
                "部门员工人数与企业配置不一致",
            )

    for employee in dataset.employees:
        if employee.manager_id is not None:
            manager = employee_map.get(employee.manager_id)
            if manager is None:
                _add(issues, "employee.manager_missing", employee.employee_id, "直属主管不存在")
            else:
                if manager.role not in {Role.MANAGER, Role.ADMIN}:
                    _add(
                        issues,
                        "employee.manager_role",
                        employee.employee_id,
                        "直属主管角色必须是 manager 或 admin",
                    )
                if manager.department != employee.department:
                    _add(
                        issues,
                        "employee.manager_department",
                        employee.employee_id,
                        "直属主管必须与员工属于同一部门",
                    )

    for department in company.departments:
        managers = [
            employee
            for employee in dataset.employees
            if employee.department == department.id and employee.role == Role.MANAGER
        ]
        if not managers:
            _add(issues, "employee.department_manager", department.id.value, "部门缺少负责人")

    if not any(employee.role == Role.ADMIN for employee in dataset.employees):
        _add(issues, "employee.admin_missing", "employees", "缺少 admin 角色员工")

    annual_used: dict[str, int] = {employee.employee_id: 0 for employee in dataset.employees}
    for record in dataset.leave_records:
        if record.employee_id not in employee_map:
            _add(issues, "leave.employee_missing", record.leave_id, "请假员工不存在")
            continue
        if record.start_date.year != BALANCE_YEAR or record.end_date.year != BALANCE_YEAR:
            _add(issues, "leave.year", record.leave_id, "请假日期必须落在余额年度内")
        if record.start_date < employee_map[record.employee_id].hire_date:
            _add(issues, "leave.hire_date", record.leave_id, "请假日期不能早于入职日期")
        if record.status == LeaveStatus.APPROVED and record.leave_type == LeaveType.ANNUAL:
            annual_used[record.employee_id] += record.days

    if len(balance_map) != len(employee_map):
        _add(issues, "balance.coverage", "leave_balances", "年假余额未覆盖全部员工")
    for employee in dataset.employees:
        balance = balance_map.get(employee.employee_id)
        if balance is None:
            _add(issues, "balance.missing", employee.employee_id, "员工缺少年假余额")
            continue
        if balance.year != BALANCE_YEAR:
            _add(issues, "balance.year", employee.employee_id, "年假余额年度错误")
        if balance.total_days != company.policies.hr.annual_leave_days:
            _add(issues, "balance.total", employee.employee_id, "年假总额度与企业配置不一致")
        expected_used = annual_used[employee.employee_id]
        if balance.used_days != expected_used:
            _add(issues, "balance.used", employee.employee_id, "已用年假与已批准年假记录不一致")
        if balance.remaining_days != balance.total_days - expected_used:
            _add(issues, "balance.remaining", employee.employee_id, "剩余年假计算不一致")

    for expense in dataset.expense_claims:
        employee = employee_map.get(expense.employee_id)
        if employee is None:
            _add(issues, "expense.employee_missing", expense.expense_id, "报销员工不存在")
            continue
        if expense.department != employee.department:
            _add(issues, "expense.department", expense.expense_id, "报销部门与员工部门不一致")
        if expense.expense_date < employee.hire_date:
            _add(issues, "expense.hire_date", expense.expense_id, "费用日期不能早于入职日期")
        if (expense.submit_date - expense.expense_date).days > company.policies.finance.reimbursement_deadline_days:
            _add(issues, "expense.deadline", expense.expense_id, "报销提交超过制度时限")

        if expense.category == ExpenseCategory.TRAVEL:
            group_id = _level_group_id(company, employee.job_level)
            if expense.trip_city not in company.travel.accommodation_standards:
                _add(issues, "expense.city", expense.expense_id, "差旅城市不在住宿标准中")
            elif group_id is None or expense.trip_nights is None:
                _add(issues, "expense.travel_data", expense.expense_id, "差旅职级或晚数缺失")
            else:
                expected_cap = Decimal(
                    company.travel.accommodation_standards[expense.trip_city][group_id]
                    * expense.trip_nights
                )
                if expense.accommodation_cap_cny != expected_cap:
                    _add(issues, "expense.cap", expense.expense_id, "住宿报销上限计算错误")
                if expense.approved_amount_cny > expected_cap:
                    _add(issues, "expense.cap_exceeded", expense.expense_id, "批准金额超过住宿上限")

        if expense.status == ApprovalStatus.APPROVED:
            expected_approved = min(
                expense.amount_cny,
                expense.accommodation_cap_cny
                if expense.accommodation_cap_cny is not None
                else expense.amount_cny,
            )
            if expense.approved_amount_cny != expected_approved:
                _add(issues, "expense.approved_amount", expense.expense_id, "批准金额计算不一致")
        elif expense.approved_amount_cny != 0:
            _add(issues, "expense.unapproved_amount", expense.expense_id, "未批准报销金额必须为 0")

        approval = approval_map.get(expense.expense_id)
        if approval is None:
            _add(issues, "approval.missing", expense.expense_id, "报销缺少审批记录")
            continue
        if approval.status != expense.status:
            _add(issues, "approval.status", expense.expense_id, "审批状态与报销状态不一致")
        approver = employee_map.get(approval.approver_id)
        if approver is None:
            _add(issues, "approval.approver_missing", expense.expense_id, "审批人不存在")
            continue
        if approver.employee_id == employee.employee_id:
            _add(issues, "approval.self", expense.expense_id, "审批人不能是报销本人")
        if approver.role not in {Role.MANAGER, Role.ADMIN}:
            _add(issues, "approval.approver_role", expense.expense_id, "审批人角色非法")
        if approval.approver_role != approver.role:
            _add(issues, "approval.approver_role_mismatch", expense.expense_id, "审批人角色记录不一致")
        if approval.status != ApprovalStatus.PENDING:
            if approval.decision_date is None:
                _add(issues, "approval.decision_missing", expense.expense_id, "审批日期缺失")
            elif approval.decision_date < expense.submit_date:
                _add(issues, "approval.decision_date", expense.expense_id, "审批日期早于提交日期")

    unknown_expenses = set(approval_map) - set(expense_map)
    for expense_id in unknown_expenses:
        _add(issues, "approval.expense_missing", expense_id, "审批记录指向不存在的报销")

    return BusinessValidationReport(
        counts={
            "employees": len(dataset.employees),
            "leave_balances": len(dataset.leave_balances),
            "leave_records": len(dataset.leave_records),
            "expense_claims": len(dataset.expense_claims),
            "approvals": len(dataset.approvals),
        },
        issues=issues,
    )
