"""虚拟企业结构化业务数据模型。"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from enterpriseagent.schemas.company import DepartmentId, Role

EmployeeId = Annotated[str, Field(pattern=r"^E\d{4}$")]
LeaveId = Annotated[str, Field(pattern=r"^L\d{4}$")]
ExpenseId = Annotated[str, Field(pattern=r"^EXP-\d{4}$")]
ApprovalId = Annotated[str, Field(pattern=r"^APR-\d{4}$")]
JobLevel = Annotated[str, Field(pattern=r"^P[1-8]$")]
Money = Annotated[Decimal, Field(ge=Decimal("0.00"))]
PositiveMoney = Annotated[Decimal, Field(gt=Decimal("0.00"))]


class StrictModel(BaseModel):
    """禁止未知字段的基础模型。"""

    model_config = ConfigDict(extra="forbid")


class EmployeeStatus(StrEnum):
    ACTIVE = "active"
    TERMINATED = "terminated"


class LeaveType(StrEnum):
    ANNUAL = "annual"
    SICK = "sick"
    PERSONAL = "personal"


class LeaveStatus(StrEnum):
    APPROVED = "approved"
    PENDING = "pending"
    REJECTED = "rejected"


class ExpenseCategory(StrEnum):
    TRAVEL = "travel"
    OFFICE = "office"
    MEALS = "meals"
    TRAINING = "training"
    OTHER = "other"


class ApprovalStatus(StrEnum):
    APPROVED = "approved"
    PENDING = "pending"
    REJECTED = "rejected"


class Employee(StrictModel):
    """员工主数据。"""

    employee_id: EmployeeId
    full_name: str = Field(min_length=1)
    email: str = Field(pattern=r"^[a-z0-9.]+@startech\.example$")
    department: DepartmentId
    job_level: JobLevel
    role: Role
    manager_id: EmployeeId | None = None
    hire_date: date
    status: EmployeeStatus = EmployeeStatus.ACTIVE

    @model_validator(mode="after")
    def validate_manager(self) -> Employee:
        if self.manager_id == self.employee_id:
            raise ValueError("员工不能成为自己的直属主管")
        return self


class LeaveBalance(StrictModel):
    """员工年度年假余额。"""

    employee_id: EmployeeId
    year: int = Field(ge=2000, le=2100)
    total_days: int = Field(ge=0)
    used_days: int = Field(ge=0)
    remaining_days: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_balance(self) -> LeaveBalance:
        if self.remaining_days != self.total_days - self.used_days:
            raise ValueError("剩余年假必须等于总额度减已使用天数")
        return self


class LeaveRecord(StrictModel):
    """请假记录。"""

    leave_id: LeaveId
    employee_id: EmployeeId
    leave_type: LeaveType
    start_date: date
    end_date: date
    days: int = Field(ge=1, le=30)
    status: LeaveStatus
    submitted_date: date
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_dates(self) -> LeaveRecord:
        if self.end_date < self.start_date:
            raise ValueError("请假结束日期不能早于开始日期")
        expected_days = (self.end_date - self.start_date).days + 1
        if self.days != expected_days:
            raise ValueError("请假天数必须与起止日期一致")
        if self.submitted_date > self.start_date:
            raise ValueError("请假申请日期不能晚于开始日期")
        return self


class ExpenseClaim(StrictModel):
    """费用报销记录。"""

    expense_id: ExpenseId
    employee_id: EmployeeId
    department: DepartmentId
    category: ExpenseCategory
    amount_cny: PositiveMoney
    expense_date: date
    submit_date: date
    status: ApprovalStatus
    description: str = Field(min_length=1)
    trip_city: str | None = None
    trip_nights: int | None = Field(default=None, ge=1, le=30)
    accommodation_cap_cny: Money | None = None
    approved_amount_cny: Money = Decimal("0.00")

    @model_validator(mode="after")
    def validate_expense(self) -> ExpenseClaim:
        if self.submit_date < self.expense_date:
            raise ValueError("报销提交日期不能早于费用发生日期")
        if self.category == ExpenseCategory.TRAVEL:
            if not self.trip_city or self.trip_nights is None:
                raise ValueError("差旅报销必须包含城市与住宿晚数")
            if self.accommodation_cap_cny is None:
                raise ValueError("差旅报销必须包含住宿报销上限")
            if self.approved_amount_cny > self.accommodation_cap_cny:
                raise ValueError("批准金额不能超过住宿报销上限")
        if self.approved_amount_cny > self.amount_cny:
            raise ValueError("批准金额不能超过实际费用")
        if self.status == ApprovalStatus.APPROVED:
            if self.approved_amount_cny <= 0:
                raise ValueError("已批准报销的批准金额必须大于 0")
        elif self.approved_amount_cny != 0:
            raise ValueError("未批准报销的批准金额必须为 0")
        return self


class ApprovalRecord(StrictModel):
    """报销审批记录，一条报销对应一条审批。"""

    approval_id: ApprovalId
    expense_id: ExpenseId
    approver_id: EmployeeId
    approver_role: Role
    status: ApprovalStatus
    decision_date: date | None = None
    comment: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_decision(self) -> ApprovalRecord:
        if self.status == ApprovalStatus.PENDING:
            if self.decision_date is not None:
                raise ValueError("待审批记录不能包含审批日期")
        elif self.decision_date is None:
            raise ValueError("已处理审批必须包含审批日期")
        return self


class BusinessDataset(StrictModel):
    """完整结构化业务数据集。"""

    employees: list[Employee] = Field(min_length=100, max_length=100)
    leave_balances: list[LeaveBalance] = Field(min_length=100, max_length=100)
    leave_records: list[LeaveRecord] = Field(min_length=300, max_length=300)
    expense_claims: list[ExpenseClaim] = Field(min_length=500, max_length=500)
    approvals: list[ApprovalRecord] = Field(min_length=500, max_length=500)

    @field_validator("employees")
    @classmethod
    def validate_unique_employees(cls, value: list[Employee]) -> list[Employee]:
        ids = [employee.employee_id for employee in value]
        if len(ids) != len(set(ids)):
            raise ValueError("员工编号不能重复")
        return value

    @field_validator("leave_records")
    @classmethod
    def validate_unique_leaves(cls, value: list[LeaveRecord]) -> list[LeaveRecord]:
        ids = [record.leave_id for record in value]
        if len(ids) != len(set(ids)):
            raise ValueError("请假记录编号不能重复")
        return value

    @field_validator("expense_claims", "approvals")
    @classmethod
    def validate_unique_ids(cls, value: list[ExpenseClaim | ApprovalRecord]) -> list[ExpenseClaim | ApprovalRecord]:
        ids = [
            item.expense_id if isinstance(item, ExpenseClaim) else item.approval_id
            for item in value
        ]
        if len(ids) != len(set(ids)):
            raise ValueError("报销或审批编号不能重复")
        return value
