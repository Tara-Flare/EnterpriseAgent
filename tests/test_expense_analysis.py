"""报销后端确定性汇总测试，不依赖真实数据库。"""

from __future__ import annotations

from decimal import Decimal

from enterpriseagent.schemas.business import ExpenseCategory
from enterpriseagent.tools.business import summarize_expense_claims


def test_summarize_expense_claims_decimal_and_latest_travel() -> None:
    records = [
        {
            "expense_id": "EXP-0002",
            "employee_id": "E0002",
            "category": ExpenseCategory.TRAVEL.value,
            "amount_cny": "900.10",
            "approved_amount_cny": "800.00",
            "accommodation_cap_cny": "800.00",
            "trip_nights": 2,
        },
        {
            "expense_id": "EXP-0001",
            "employee_id": "E0002",
            "category": ExpenseCategory.OFFICE.value,
            "amount_cny": "100.20",
            "approved_amount_cny": "50.10",
        },
    ]

    summary = summarize_expense_claims(records)

    assert summary["total_amount_cny"] == "1000.30"
    assert summary["total_approved_amount_cny"] == "850.10"
    assert summary["total_unapproved_amount_cny"] == "150.20"
    assert summary["by_category"]["travel"] == {
        "count": 1,
        "amount_cny": "900.10",
        "approved_amount_cny": "800.00",
    }
    latest = summary["latest_travel"]
    assert latest["expense_id"] == "EXP-0002"
    assert latest["cap_per_night_cny"] == "400.00"
    assert latest["amount_over_cap_cny"] == "100.10"
    assert latest["approved_over_cap_cny"] == "0.00"
    assert latest["amount_within_cap"] is False
    assert latest["approved_within_cap"] is True
    assert records[0]["amount_cny"] == "900.10"


def test_summarize_expense_claims_handles_missing_and_invalid_values() -> None:
    records = [
        {
            "expense_id": "EXP-0003",
            "employee_id": "E0002",
            "category": ExpenseCategory.TRAVEL.value,
            "amount_cny": None,
            "approved_amount_cny": "0.00",
            "accommodation_cap_cny": None,
            "trip_nights": None,
        }
    ]

    summary = summarize_expense_claims(records)

    assert summary["count"] == 1
    assert summary["invalid_amount_count"] == 1
    assert summary["total_amount_cny"] == "0.00"
    latest = summary["latest_travel"]
    assert latest is not None
    assert latest["amount_valid"] is False
    assert latest["cap_valid"] is False
    assert latest["amount_within_cap"] is None
    assert Decimal(summary["total_amount_cny"]) == Decimal("0.00")


def test_summarize_latest_travel_is_order_independent() -> None:
    records = [
        {
            "expense_id": "EXP-0001",
            "employee_id": "E0002",
            "category": "travel",
            "amount_cny": "100.00",
            "approved_amount_cny": "100.00",
            "accommodation_cap_cny": "200.00",
            "trip_nights": 1,
            "expense_date": "2026-01-01",
        },
        {
            "expense_id": "EXP-0002",
            "employee_id": "E0002",
            "category": "travel",
            "amount_cny": "300.00",
            "approved_amount_cny": "300.00",
            "accommodation_cap_cny": "400.00",
            "trip_nights": 1,
            "expense_date": "2026-06-01",
        },
    ]

    summary = summarize_expense_claims(records)

    assert summary["latest_travel"]["expense_id"] == "EXP-0002"


def test_summarize_rejects_non_finite_negative_and_malformed_values() -> None:
    records = [
        {
            "expense_id": "EXP-0001",
            "employee_id": "E0002",
            "category": "office",
            "amount_cny": "NaN",
            "approved_amount_cny": "0.00",
        },
        {
            "expense_id": "EXP-0002",
            "employee_id": "E0002",
            "category": "office",
            "amount_cny": "Infinity",
            "approved_amount_cny": "0.00",
        },
        {
            "expense_id": "EXP-0003",
            "employee_id": "E0002",
            "category": "office",
            "amount_cny": "-1.00",
            "approved_amount_cny": "-0.01",
        },
        {
            "expense_id": "EXP-0004",
            "employee_id": "E0002",
            "category": "travel",
            "amount_cny": "100.00",
            "approved_amount_cny": "100.00",
            "accommodation_cap_cny": "-Infinity",
            "trip_nights": 0,
        },
        {
            "expense_id": "EXP-0005",
            "employee_id": "E0002",
            "category": "office",
            "amount_cny": "not-a-number",
            "approved_amount_cny": "0.00",
        },
        {
            "expense_id": "EXP-0006",
            "employee_id": "E0002",
            "category": "office",
            "amount_cny": "10.00",
            "approved_amount_cny": "-0.01",
        },
    ]

    summary = summarize_expense_claims(records)

    assert summary["invalid_amount_count"] == 4
    assert summary["invalid_approved_count"] == 1
    assert summary["invalid_cap_count"] == 1
    assert summary["invalid_nights_count"] == 1
    assert summary["total_amount_cny"] == "110.00"
    assert summary["complete"] is False
    assert "invalid_recorded_cap" in summary["constraint_violations"]
    assert "invalid_trip_nights" in summary["constraint_violations"]


def test_summarize_preserves_decimal_precision_and_detects_cap_conflict() -> None:
    records = [
        {
            "expense_id": "EXP-0010",
            "employee_id": "E0002",
            "category": "travel",
            "expense_date": "2026-06-01",
            "amount_cny": "900.10",
            "approved_amount_cny": "800.00",
            "accommodation_cap_cny": "800.00",
            "trip_nights": 2,
        },
        {
            "expense_id": "EXP-0011",
            "employee_id": "E0002",
            "category": "travel",
            "expense_date": "2026-01-01",
            "amount_cny": "0.10",
            "approved_amount_cny": "0.00",
            "accommodation_cap_cny": "0.20",
            "trip_nights": 1,
        },
    ]

    summary = summarize_expense_claims(records)
    latest = summary["latest_travel"]

    assert summary["total_amount_cny"] == "900.20"
    assert summary["total_approved_amount_cny"] == "800.00"
    assert latest["amount_cny"] == "900.10"
    assert latest["recorded_accommodation_cap_cny"] == "800.00"
    assert latest["amount_within_cap"] is False
    assert latest["amount_over_cap_cny"] == "100.10"
    assert latest["cap_source"] == "database_record"
    assert latest["policy_comparison_available"] is False
    assert "amount_exceeds_recorded_cap" in latest["business_constraint_violations"]
    assert summary["complete"] is False


def test_summarize_approved_exceeding_amount_or_cap_is_incomplete() -> None:
    records = [
        {
            "expense_id": "EXP-0020",
            "employee_id": "E0002",
            "category": "travel",
            "amount_cny": "100.00",
            "approved_amount_cny": "200.00",
            "accommodation_cap_cny": "150.00",
            "trip_nights": 1,
        }
    ]

    latest = summarize_expense_claims(records)["latest_travel"]

    assert latest["business_constraints_valid"] is False
    assert set(latest["business_constraint_violations"]) == {
        "approved_exceeds_amount",
        "approved_exceeds_recorded_cap",
    }
