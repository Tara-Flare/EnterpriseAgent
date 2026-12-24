"""结构化业务数据生成与校验测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from enterpriseagent.data_generation.business_data import (
    generate_business_data,
    load_business_data,
    save_business_data,
)
from enterpriseagent.data_generation.business_validation import validate_business_data
from enterpriseagent.schemas.business import ApprovalStatus, ExpenseCategory
from enterpriseagent.schemas.company import CompanyConfig, load_company_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"


@pytest.fixture
def company() -> CompanyConfig:
    return load_company_config(CONFIG_PATH)


def test_generate_counts_and_validate(company: CompanyConfig) -> None:
    dataset = generate_business_data(company)

    assert len(dataset.employees) == 100
    assert len(dataset.leave_balances) == 100
    assert len(dataset.leave_records) == 300
    assert len(dataset.expense_claims) == 500
    assert len(dataset.approvals) == 500

    report = validate_business_data(dataset, company)

    assert report.ok
    assert report.counts["employees"] == 100


def test_generation_is_deterministic(company: CompanyConfig) -> None:
    first = generate_business_data(company)
    second = generate_business_data(company)

    assert first.model_dump() == second.model_dump()


def test_leave_balance_matches_approved_annual_leave(company: CompanyConfig) -> None:
    dataset = generate_business_data(company)
    used = {employee.employee_id: 0 for employee in dataset.employees}
    for record in dataset.leave_records:
        if record.leave_type.value == "annual" and record.status.value == "approved":
            used[record.employee_id] += record.days

    for balance in dataset.leave_balances:
        assert balance.used_days == used[balance.employee_id]
        assert balance.remaining_days == balance.total_days - balance.used_days


def test_travel_expense_respects_accommodation_cap(company: CompanyConfig) -> None:
    dataset = generate_business_data(company)
    travel = [
        expense
        for expense in dataset.expense_claims
        if expense.category == ExpenseCategory.TRAVEL
    ]
    assert travel

    for expense in travel:
        assert expense.accommodation_cap_cny is not None
        assert expense.approved_amount_cny <= expense.accommodation_cap_cny
        if expense.status == ApprovalStatus.APPROVED:
            assert expense.approved_amount_cny == min(
                expense.amount_cny,
                expense.accommodation_cap_cny,
            )


def test_broken_leave_balance_is_detected(company: CompanyConfig) -> None:
    dataset = generate_business_data(company)
    first = dataset.leave_balances[0]
    broken = first.model_copy(update={"remaining_days": first.remaining_days + 1})
    tampered = dataset.model_copy(
        update={"leave_balances": [broken, *dataset.leave_balances[1:]]}
    )

    report = validate_business_data(tampered, company)

    assert not report.ok
    assert any(issue.code == "balance.remaining" for issue in report.issues)


def test_approval_status_mismatch_is_detected(company: CompanyConfig) -> None:
    dataset = generate_business_data(company)
    first = dataset.approvals[0]
    broken = first.model_copy(update={"status": ApprovalStatus.PENDING})
    tampered = dataset.model_copy(
        update={"approvals": [broken, *dataset.approvals[1:]]}
    )

    report = validate_business_data(tampered, company)

    assert not report.ok
    assert any(issue.code == "approval.status" for issue in report.issues)


def test_save_and_load_roundtrip(tmp_path: Path, company: CompanyConfig) -> None:
    dataset = generate_business_data(company)
    save_business_data(dataset, tmp_path, seed=20260101)

    loaded = load_business_data(tmp_path)

    assert loaded.model_dump() == dataset.model_dump()
    assert (tmp_path / "manifest.json").is_file()
