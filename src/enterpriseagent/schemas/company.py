"""企业业务配置模型。

配置文件 `configs/company.yaml` 是本阶段业务规则的唯一事实来源。
加载配置时会执行完整校验，任何未知字段或业务规则冲突都会明确报错。
"""

from __future__ import annotations

from datetime import date, time
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    field_validator,
    model_validator,
)


class StrictModel(BaseModel):
    """禁止未知字段的基础模型。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DepartmentId(StrEnum):
    """企业部门标识。"""

    HR = "hr"
    FINANCE = "finance"
    ADMIN = "admin"
    IT = "it"
    PRODUCT = "product"


class Role(StrEnum):
    """系统用户角色。"""

    EMPLOYEE = "employee"
    MANAGER = "manager"
    ADMIN = "admin"


class CompanyInfo(StrictModel):
    """企业基本信息。"""

    name_zh: str = Field(min_length=1)
    name_en: str = Field(min_length=1)
    industry: str = Field(min_length=1)
    employee_count: PositiveInt
    language: str = Field(min_length=1)
    currency: str = Field(min_length=1)


class DepartmentConfig(StrictModel):
    """部门配置。"""

    id: DepartmentId
    name: str = Field(min_length=1)
    employee_count: PositiveInt


class JobLevelGroupConfig(StrictModel):
    """职级组配置，例如 P1-P3 初级员工。"""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    name: str = Field(min_length=1)
    levels: list[str] = Field(min_length=1)


class TravelConfig(StrictModel):
    """差旅制度配置。"""

    version: str = Field(min_length=1)
    effective_date: date
    accommodation_standards: dict[str, dict[str, Annotated[int, Field(ge=0)]]] = (
        Field(min_length=1)
    )
    approval_flows: dict[str, list[str]] = Field(min_length=1)
    reimbursement_materials: list[str] = Field(min_length=1)
    calculation_rules: list[str] = Field(min_length=1)

    @field_validator("accommodation_standards")
    @classmethod
    def validate_standards(cls, value: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
        group_sets: list[set[str]] = []
        for city, standards in value.items():
            if not city.strip():
                raise ValueError("住宿标准中的城市名称不能为空")
            if not standards:
                raise ValueError(f"城市 {city} 的住宿标准不能为空")
            group_sets.append(set(standards))

        # 各城市必须覆盖同一组职级，避免文档表格出现空列。
        if any(groups != group_sets[0] for groups in group_sets):
            raise ValueError("每个城市的住宿标准必须覆盖相同的职级组")
        return value

    @model_validator(mode="after")
    def validate_flows(self) -> TravelConfig:
        standard_groups = set(next(iter(self.accommodation_standards.values())))
        flow_groups = set(self.approval_flows)
        if flow_groups != standard_groups:
            raise ValueError("审批流程必须覆盖全部职级组，且不能包含未知职级组")

        for group, nodes in self.approval_flows.items():
            if not nodes:
                raise ValueError(f"职级组 {group} 的审批节点不能为空")
            if any(not node.strip() for node in nodes):
                raise ValueError(f"职级组 {group} 的审批节点不能为空")

        for field_name, values in (
            ("报销材料", self.reimbursement_materials),
            ("金额计算规则", self.calculation_rules),
        ):
            if any(not value.strip() for value in values):
                raise ValueError(f"{field_name}不能包含空内容")
        return self


class AttendanceConfig(StrictModel):
    """考勤制度配置。"""

    work_start: time
    work_end: time
    lunch_break_minutes: Annotated[int, Field(gt=0)]
    workdays: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_time_range(self) -> AttendanceConfig:
        if self.work_end <= self.work_start:
            raise ValueError("下班时间必须晚于上班时间")
        if any(not day.strip() for day in self.workdays):
            raise ValueError("工作日不能包含空内容")
        return self


class HRPolicyConfig(StrictModel):
    """人事制度参数。"""

    probation_months: PositiveInt
    annual_leave_days: PositiveInt
    performance_cycle: str = Field(min_length=1)
    training_hours_per_year: PositiveInt


class FinancePolicyConfig(StrictModel):
    """财务制度参数。"""

    reimbursement_deadline_days: PositiveInt
    purchase_approval_threshold_cny: PositiveInt
    budget_cycle: str = Field(min_length=1)
    accepted_invoice_types: list[str] = Field(min_length=1)


class AdminPolicyConfig(StrictModel):
    """行政制度参数。"""

    office_supply_monthly_limit_cny: PositiveInt
    asset_inventory_cycle: str = Field(min_length=1)
    meeting_room_advance_minutes: PositiveInt
    visitor_registration_required: bool
    wellness_allowance_cny: PositiveInt
    contract_review_days: PositiveInt


class ITPolicyConfig(StrictModel):
    """IT 制度参数。"""

    password_rotation_days: PositiveInt
    mfa_required: bool
    code_review_required: bool
    backup_frequency: str = Field(min_length=1)
    backup_retention_days: PositiveInt
    release_window: str = Field(min_length=1)


class ProductPolicyConfig(StrictModel):
    """产品制度参数。"""

    requirement_review_days: PositiveInt
    release_cycle: str = Field(min_length=1)
    gray_release_percent: Annotated[int, Field(ge=1, le=100)]
    defect_response_hours: PositiveInt
    metric_review_cycle: str = Field(min_length=1)


class PoliciesConfig(StrictModel):
    """各部门制度参数集合。"""

    hr: HRPolicyConfig
    finance: FinancePolicyConfig
    admin: AdminPolicyConfig
    it: ITPolicyConfig
    product: ProductPolicyConfig


class CompanyConfig(StrictModel):
    """完整企业配置。"""

    company: CompanyInfo
    departments: list[DepartmentConfig] = Field(min_length=1)
    job_level_groups: list[JobLevelGroupConfig] = Field(min_length=1)
    roles: list[Role] = Field(min_length=1)
    permissions: dict[Role, list[str]]
    travel: TravelConfig
    attendance: AttendanceConfig
    policies: PoliciesConfig

    @field_validator("departments")
    @classmethod
    def validate_unique_departments(
        cls, value: list[DepartmentConfig]
    ) -> list[DepartmentConfig]:
        ids = [department.id for department in value]
        if len(ids) != len(set(ids)):
            raise ValueError("部门标识不能重复")
        return value

    @field_validator("roles")
    @classmethod
    def validate_unique_roles(cls, value: list[Role]) -> list[Role]:
        if len(value) != len(set(value)):
            raise ValueError("角色不能重复")
        return value

    @field_validator("permissions")
    @classmethod
    def validate_permission_values(
        cls, value: dict[Role, list[str]]
    ) -> dict[Role, list[str]]:
        for role, items in value.items():
            if not items:
                raise ValueError(f"角色 {role} 的权限列表不能为空")
            if any(not item.strip() for item in items):
                raise ValueError(f"角色 {role} 的权限列表不能包含空内容")
        return value

    @model_validator(mode="after")
    def validate_company_rules(self) -> CompanyConfig:
        total = sum(department.employee_count for department in self.departments)
        if total != self.company.employee_count:
            raise ValueError(
                f"部门人数之和（{total}）必须等于企业员工总人数"
                f"（{self.company.employee_count}）"
            )

        group_ids = [group.id for group in self.job_level_groups]
        if len(group_ids) != len(set(group_ids)):
            raise ValueError("职级组标识不能重复")

        all_levels = [level for group in self.job_level_groups for level in group.levels]
        expected_levels = {f"P{index}" for index in range(1, 9)}
        if len(all_levels) != len(expected_levels) or set(all_levels) != expected_levels:
            raise ValueError("职级必须完整覆盖 P1 至 P8，且不能重复")
        if any(not level.startswith("P") for level in all_levels):
            raise ValueError("职级编码必须使用 P 前缀")

        standards_groups = set(next(iter(self.travel.accommodation_standards.values())))
        if standards_groups != set(group_ids):
            raise ValueError("住宿标准必须覆盖全部职级组，且不能包含未知职级组")
        if set(self.travel.approval_flows) != set(group_ids):
            raise ValueError("审批流程必须覆盖全部职级组，且不能包含未知职级组")

        if set(self.permissions) != set(self.roles):
            raise ValueError("权限配置必须且只能覆盖 roles 中列出的角色")

        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> CompanyConfig:
        """从 YAML 文件加载并校验企业配置。"""

        config_path = Path(path)
        if not config_path.is_file():
            raise FileNotFoundError(f"企业配置文件不存在：{config_path}")

        with config_path.open("r", encoding="utf-8") as file:
            raw: Any = yaml.safe_load(file)

        if not isinstance(raw, dict):
            raise TypeError(f"企业配置文件顶层必须是映射结构：{config_path}")
        return cls.model_validate(raw)


def load_company_config(path: str | Path) -> CompanyConfig:
    """加载企业配置并返回经过校验的模型对象。"""

    return CompanyConfig.from_yaml(path)
