"""虚拟企业结构化业务数据生成。

使用固定随机种子、Faker 与 company.yaml 中的确定性业务规则生成员工、
年假余额、请假、报销与审批数据。所有数据均为虚拟数据，不包含真实个人信息。
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from faker import Faker

from enterpriseagent.schemas.business import (
    ApprovalRecord,
    ApprovalStatus,
    BusinessDataset,
    Employee,
    EmployeeStatus,
    ExpenseCategory,
    ExpenseClaim,
    LeaveBalance,
    LeaveRecord,
    LeaveStatus,
    LeaveType,
)
from enterpriseagent.schemas.company import CompanyConfig, Role

DATA_VERSION = "1.0"
DEFAULT_SEED = 20260101
BALANCE_YEAR = 2026
LEAVE_START = date(2026, 1, 15)
EXPENSE_START = date(2026, 1, 10)
ANNUAL_LEAVE_CAP = 8

LEAVE_REASONS = {
    LeaveType.ANNUAL: ["年度休假安排", "个人年假出行", "调休与年假合并使用"],
    LeaveType.SICK: ["身体不适就医", "感冒发烧休息", "门诊复查"],
    LeaveType.PERSONAL: ["处理个人事务", "家庭事务安排", "办理证件"],
}
EXPENSE_DESCRIPTIONS = {
    ExpenseCategory.OFFICE: ["办公文具采购", "打印耗材采购", "部门办公用品补充"],
    ExpenseCategory.MEALS: ["项目加班餐费", "部门会议餐费", "客户接待餐费"],
    ExpenseCategory.TRAINING: ["外部培训报名费", "技术书籍采购", "认证考试费用"],
    ExpenseCategory.OTHER: ["快递与邮寄费用", "临时办公服务", "其他日常经营支出"],
}


def _next_level(index: int) -> str:
    return f"P{index % 6 + 1}"


def _generate_employees(
    company: CompanyConfig,
    rng: random.Random,
    faker: Faker,
) -> list[Employee]:
    employees: list[Employee] = []
    admin_indexes = {9, 49, 89}
    global_index = 0

    for dept_index, department in enumerate(company.departments):
        head_id = f"E{global_index + 1:04d}"
        for local_index in range(department.employee_count):
            employee_id = f"E{global_index + 1:04d}"
            if local_index == 0:
                role = Role.MANAGER
                job_level = "P8" if dept_index % 2 == 0 else "P7"
                manager_id = None
            else:
                role = Role.ADMIN if global_index in admin_indexes else Role.EMPLOYEE
                job_level = _next_level(local_index - 1)
                manager_id = head_id

            hire_date = date(2018, 1, 1) + timedelta(days=rng.randrange(0, 2600))
            employees.append(
                Employee(
                    employee_id=employee_id,
                    full_name=faker.name(),
                    email=f"user{global_index + 1:03d}@startech.example",
                    department=department.id,
                    job_level=job_level,
                    role=role,
                    manager_id=manager_id,
                    hire_date=hire_date,
                    status=EmployeeStatus.ACTIVE,
                )
            )
            global_index += 1
    return employees


def _generate_leave_records(
    employees: list[Employee],
    rng: random.Random,
) -> tuple[list[LeaveRecord], dict[str, int]]:
    records: list[LeaveRecord] = []
    annual_used: dict[str, int] = {employee.employee_id: 0 for employee in employees}

    for index in range(300):
        employee = rng.choice(employees)
        roll = rng.random()
        if roll < 0.4:
            leave_type = LeaveType.ANNUAL
        elif roll < 0.75:
            leave_type = LeaveType.SICK
        else:
            leave_type = LeaveType.PERSONAL

        days = rng.randint(1, 3)
        start = LEAVE_START + timedelta(days=rng.randrange(0, 270))
        end = start + timedelta(days=days - 1)
        submitted = start - timedelta(days=rng.randint(1, 10))

        status_roll = rng.random()
        if status_roll < 0.7:
            status = LeaveStatus.APPROVED
        elif status_roll < 0.9:
            status = LeaveStatus.PENDING
        else:
            status = LeaveStatus.REJECTED

        if (
            leave_type == LeaveType.ANNUAL
            and status == LeaveStatus.APPROVED
            and annual_used[employee.employee_id] + days > ANNUAL_LEAVE_CAP
        ):
            status = LeaveStatus.PENDING
        if leave_type == LeaveType.ANNUAL and status == LeaveStatus.APPROVED:
            annual_used[employee.employee_id] += days

        records.append(
            LeaveRecord(
                leave_id=f"L{index + 1:04d}",
                employee_id=employee.employee_id,
                leave_type=leave_type,
                start_date=start,
                end_date=end,
                days=days,
                status=status,
                submitted_date=submitted,
                reason=rng.choice(LEAVE_REASONS[leave_type]),
            )
        )
    return records, annual_used


def _level_group_id(company: CompanyConfig, job_level: str) -> str:
    for group in company.job_level_groups:
        if job_level in group.levels:
            return group.id
    raise ValueError(f"未知职级：{job_level}")


def _travel_expense(
    company: CompanyConfig,
    rng: random.Random,
    employee: Employee,
    index: int,
    expense_date: date,
    submit_date: date,
    status: ApprovalStatus,
) -> ExpenseClaim:
    city = rng.choice(list(company.travel.accommodation_standards))
    nights = rng.randint(1, 5)
    group_id = _level_group_id(company, employee.job_level)
    per_night = company.travel.accommodation_standards[city][group_id]
    cap = Decimal(per_night * nights)
    amount = (cap * Decimal(str(rng.uniform(0.7, 1.2)))).quantize(Decimal("0.01"))
    approved = min(amount, cap).quantize(Decimal("0.01")) if status == ApprovalStatus.APPROVED else Decimal("0.00")
    return ExpenseClaim(
        expense_id=f"EXP-{index + 1:04d}",
        employee_id=employee.employee_id,
        department=employee.department,
        category=ExpenseCategory.TRAVEL,
        amount_cny=amount,
        expense_date=expense_date,
        submit_date=submit_date,
        status=status,
        description=f"差旅住宿报销：{city}{nights}晚",
        trip_city=city,
        trip_nights=nights,
        accommodation_cap_cny=cap,
        approved_amount_cny=approved,
    )


def _generate_expenses(
    company: CompanyConfig,
    employees: list[Employee],
    rng: random.Random,
) -> list[ExpenseClaim]:
    expenses: list[ExpenseClaim] = []
    for index in range(500):
        employee = rng.choice(employees)
        roll = rng.random()
        if roll < 0.3:
            category = ExpenseCategory.TRAVEL
        elif roll < 0.5:
            category = ExpenseCategory.OFFICE
        elif roll < 0.7:
            category = ExpenseCategory.MEALS
        elif roll < 0.85:
            category = ExpenseCategory.TRAINING
        else:
            category = ExpenseCategory.OTHER

        expense_date = EXPENSE_START + timedelta(days=rng.randrange(0, 280))
        submit_date = expense_date + timedelta(days=rng.randint(1, 30))
        status_roll = rng.random()
        if status_roll < 0.7:
            status = ApprovalStatus.APPROVED
        elif status_roll < 0.9:
            status = ApprovalStatus.PENDING
        else:
            status = ApprovalStatus.REJECTED

        if category == ExpenseCategory.TRAVEL:
            expenses.append(
                _travel_expense(
                    company,
                    rng,
                    employee,
                    index,
                    expense_date,
                    submit_date,
                    status,
                )
            )
            continue

        amount = Decimal(str(rng.uniform(50, 5000))).quantize(Decimal("0.01"))
        approved = amount if status == ApprovalStatus.APPROVED else Decimal("0.00")
        expenses.append(
            ExpenseClaim(
                expense_id=f"EXP-{index + 1:04d}",
                employee_id=employee.employee_id,
                department=employee.department,
                category=category,
                amount_cny=amount,
                expense_date=expense_date,
                submit_date=submit_date,
                status=status,
                description=rng.choice(EXPENSE_DESCRIPTIONS[category]),
                approved_amount_cny=approved,
            )
        )
    return expenses


def _generate_approvals(
    employees: list[Employee],
    expenses: list[ExpenseClaim],
    rng: random.Random,
) -> list[ApprovalRecord]:
    employee_map = {employee.employee_id: employee for employee in employees}
    admin_ids = [employee.employee_id for employee in employees if employee.role == Role.ADMIN]
    approvals: list[ApprovalRecord] = []

    for index, expense in enumerate(expenses):
        employee = employee_map[expense.employee_id]
        if employee.manager_id is not None:
            approver_id = employee.manager_id
        else:
            approver_id = next(admin for admin in admin_ids if admin != employee.employee_id)
        approver = employee_map[approver_id]

        decision_date = None
        if expense.status != ApprovalStatus.PENDING:
            decision_date = expense.submit_date + timedelta(days=rng.randint(1, 5))

        if expense.status == ApprovalStatus.APPROVED:
            comment = "材料齐全，同意报销"
        elif expense.status == ApprovalStatus.REJECTED:
            comment = "凭证不符合报销要求，予以退回"
        else:
            comment = "待审批"

        approvals.append(
            ApprovalRecord(
                approval_id=f"APR-{index + 1:04d}",
                expense_id=expense.expense_id,
                approver_id=approver_id,
                approver_role=approver.role,
                status=expense.status,
                decision_date=decision_date,
                comment=comment,
            )
        )
    return approvals


def generate_business_data(
    company: CompanyConfig,
    *,
    seed: int = DEFAULT_SEED,
) -> BusinessDataset:
    """生成完整的虚拟结构化业务数据。"""

    rng = random.Random(seed)
    faker = Faker("zh_CN")
    faker.seed_instance(seed)

    employees = _generate_employees(company, rng, faker)
    leave_records, annual_used = _generate_leave_records(employees, rng)
    leave_balances = [
        LeaveBalance(
            employee_id=employee.employee_id,
            year=BALANCE_YEAR,
            total_days=company.policies.hr.annual_leave_days,
            used_days=annual_used[employee.employee_id],
            remaining_days=company.policies.hr.annual_leave_days
            - annual_used[employee.employee_id],
        )
        for employee in employees
    ]
    expenses = _generate_expenses(company, employees, rng)
    approvals = _generate_approvals(employees, expenses, rng)

    return BusinessDataset(
        employees=employees,
        leave_balances=leave_balances,
        leave_records=leave_records,
        expense_claims=expenses,
        approvals=approvals,
    )


def save_business_data(dataset: BusinessDataset, output_dir: Path, *, seed: int) -> None:
    """将业务数据保存为 JSON 文件与清单。"""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload = dataset.model_dump(mode="json")
    files = {
        "employees": "employees.json",
        "leave_balances": "leave_balances.json",
        "leave_records": "leave_records.json",
        "expense_claims": "expense_claims.json",
        "approvals": "approvals.json",
    }
    for key, filename in files.items():
        (output / filename).write_text(
            json.dumps(payload[key], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    manifest = {
        "data_version": DATA_VERSION,
        "seed": seed,
        "company": "星辰科技",
        "counts": {key: len(payload[key]) for key in files},
        "files": list(files.values()),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_business_data(input_dir: Path) -> BusinessDataset:
    """从 JSON 文件加载业务数据。"""

    source = Path(input_dir)
    data = {
        key: json.loads((source / filename).read_text(encoding="utf-8"))
        for key, filename in {
            "employees": "employees.json",
            "leave_balances": "leave_balances.json",
            "leave_records": "leave_records.json",
            "expense_claims": "expense_claims.json",
            "approvals": "approvals.json",
        }.items()
    }
    return BusinessDataset.model_validate(data)
