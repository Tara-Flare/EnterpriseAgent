"""MySQL 只读业务工具与真实数据库集成测试。"""

from __future__ import annotations

import os
from decimal import Decimal
from pathlib import Path

import pytest

pymysql = pytest.importorskip("pymysql")

from enterpriseagent.config import Settings
from enterpriseagent.db.client import DatabaseError, DatabaseQueryError, MySQLClient
from enterpriseagent.schemas.business import ApprovalStatus, ExpenseCategory
from enterpriseagent.tools.business import (
    BusinessIdentityInvalid,
    BusinessPermissionError,
    BusinessRecordNotFound,
    get_approval_status,
    get_employee_profile,
    get_expense_claims,
    get_leave_balance,
    get_leave_records,
    load_user_context,
    summarize_expense_claims,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def settings():
    password = os.environ.get("MYSQL_APP_PASSWORD")
    if not password:
        pytest.skip("MySQL 集成测试需要 MYSQL_APP_PASSWORD；测试不读取 .env")
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key="sk-test",
        llm_base_url="https://api.example.com",
        llm_model="test-model",
        mysql_host=os.environ.get("MYSQL_HOST", "127.0.0.1"),
        mysql_port=int(os.environ.get("MYSQL_PORT", "3306")),
        mysql_database=os.environ.get("MYSQL_DATABASE", "enterpriseagent"),
        mysql_init_user=os.environ.get("MYSQL_INIT_USER", "root"),
        mysql_init_password=os.environ.get("MYSQL_INIT_PASSWORD") or None,
        mysql_app_user=os.environ.get("MYSQL_APP_USER", "enterpriseagent_app"),
        mysql_app_password=password,
        mysql_connect_timeout=2.0,
    )


@pytest.fixture(scope="module")
def client(settings):
    candidate = MySQLClient(settings)
    try:
        candidate.fetch_all("SELECT 1 AS ok")
    except (DatabaseError, pymysql.MySQLError) as error:  # pragma: no cover
        pytest.skip(f"MySQL not available: {error}")
    yield candidate
    candidate.close()


def find_employee(client: MySQLClient, role: str, department: str) -> str:
    row = client.fetch_one(
        "SELECT employee_id FROM employees WHERE role = %s AND department = %s "
        "ORDER BY employee_id LIMIT 1",
        (role, department),
    )
    assert row is not None
    return row["employee_id"]


def find_department_employee(
    client: MySQLClient,
    department: str,
    exclude: str,
) -> str:
    row = client.fetch_one(
        "SELECT employee_id FROM employees WHERE department = %s "
        "AND employee_id <> %s ORDER BY employee_id LIMIT 1",
        (department, exclude),
    )
    assert row is not None
    return row["employee_id"]


def test_mysql_client_rejects_write_sql(settings) -> None:
    candidate = MySQLClient(settings)
    with pytest.raises(DatabaseQueryError):
        candidate.fetch_all("DELETE FROM employees")
    with pytest.raises(DatabaseQueryError):
        candidate.fetch_all("SELECT 1; SELECT 2")


def test_table_counts_and_foreign_keys(client) -> None:
    expected = {
        "employees": 100,
        "leave_balances": 100,
        "leave_records": 300,
        "expense_claims": 500,
        "approval_records": 500,
    }
    for table, count in expected.items():
        row = client.fetch_one(f"SELECT COUNT(*) AS c FROM {table}")
        assert row is not None
        assert row["c"] == count

    orphan_checks = [
        (
            "SELECT COUNT(*) AS c FROM leave_balances lb LEFT JOIN employees e "
            "ON e.employee_id = lb.employee_id WHERE e.employee_id IS NULL"
        ),
        (
            "SELECT COUNT(*) AS c FROM leave_records lr LEFT JOIN employees e "
            "ON e.employee_id = lr.employee_id WHERE e.employee_id IS NULL"
        ),
        (
            "SELECT COUNT(*) AS c FROM expense_claims ec LEFT JOIN employees e "
            "ON e.employee_id = ec.employee_id WHERE e.employee_id IS NULL"
        ),
        (
            "SELECT COUNT(*) AS c FROM approval_records ar LEFT JOIN expense_claims ec "
            "ON ec.expense_id = ar.expense_id WHERE ec.expense_id IS NULL"
        ),
        (
            "SELECT COUNT(*) AS c FROM approval_records ar LEFT JOIN employees e "
            "ON e.employee_id = ar.approver_id WHERE e.employee_id IS NULL"
        ),
    ]
    for query in orphan_checks:
        row = client.fetch_one(query)
        assert row is not None
        assert row["c"] == 0


def test_import_is_idempotent(settings, tmp_path: Path) -> None:
    if os.environ.get("RUN_MYSQL_WRITE_TESTS") != "1":
        pytest.skip("写入型 MySQL 初始化测试需显式 RUN_MYSQL_WRITE_TESTS=1，避免改动既有数据库")
    from enterpriseagent.data_generation.business_data import (
        DEFAULT_SEED,
        generate_business_data,
        save_business_data,
    )
    from enterpriseagent.db.init import init_database
    from enterpriseagent.schemas.company import load_company_config

    company = load_company_config(PROJECT_ROOT / "configs" / "company.yaml")
    dataset = generate_business_data(company, seed=DEFAULT_SEED)
    data_dir = tmp_path / "structured"
    save_business_data(dataset, data_dir, seed=DEFAULT_SEED)
    summary = init_database(
        settings,
        schema_path=PROJECT_ROOT / "sql" / "schema.sql",
        data_dir=data_dir,
    )
    assert summary["inserted"] == {
        "employees": 0,
        "leave_balances": 0,
        "leave_records": 0,
        "expense_claims": 0,
        "approval_records": 0,
    }
    assert summary["counts"]["employees"] == 100
    assert summary["counts"]["approval_records"] == 500


def test_amount_precision_matches_source(client) -> None:
    from enterpriseagent.data_generation.business_data import generate_business_data
    from enterpriseagent.schemas.company import load_company_config

    company = load_company_config(PROJECT_ROOT / "configs" / "company.yaml")
    dataset = generate_business_data(company)
    expected = dataset.expense_claims[0]
    row = client.fetch_one(
        "SELECT amount_cny, approved_amount_cny FROM expense_claims "
        "WHERE expense_id = %s",
        (expected.expense_id,),
    )
    assert row is not None
    assert Decimal(str(row["amount_cny"])) == expected.amount_cny
    assert Decimal(str(row["approved_amount_cny"])) == expected.approved_amount_cny


def test_employee_can_query_self_but_not_others(client) -> None:
    employee_id = find_employee(client, "employee", "hr")
    manager_id = find_employee(client, "manager", "hr")
    user = load_user_context(client, employee_id)

    profile = get_employee_profile(client, user)
    assert profile["employee_id"] == employee_id
    assert get_leave_balance(client, user)["employee_id"] == employee_id
    records = get_leave_records(client, user, limit=1000)
    assert len(records) <= 50
    expenses = get_expense_claims(client, user, status=ApprovalStatus.APPROVED)
    assert all(row["employee_id"] == employee_id for row in expenses)
    if expenses:
        approval = get_approval_status(client, user, expenses[0]["expense_id"])
        assert approval["expense_id"] == expenses[0]["expense_id"]

    with pytest.raises(BusinessPermissionError):
        get_employee_profile(client, user, manager_id)
    with pytest.raises(BusinessPermissionError):
        get_leave_balance(client, user, manager_id)
    with pytest.raises(BusinessPermissionError):
        get_expense_claims(client, user, manager_id)


def test_manager_can_query_same_department_only(client) -> None:
    manager_id = find_employee(client, "manager", "finance")
    same_dept = find_department_employee(client, "finance", manager_id)
    other_manager = find_employee(client, "manager", "admin")
    user = load_user_context(client, manager_id)

    assert get_employee_profile(client, user, same_dept)["employee_id"] == same_dept
    assert get_leave_balance(client, user, same_dept)["employee_id"] == same_dept

    with pytest.raises(BusinessPermissionError):
        get_employee_profile(client, user, other_manager)
    with pytest.raises(BusinessPermissionError):
        get_expense_claims(client, user, other_manager)


def test_admin_does_not_automatically_access_other_employees(client) -> None:
    admin_id = find_employee(client, "admin", "hr")
    other_manager = find_employee(client, "manager", "hr")
    user = load_user_context(client, admin_id)

    assert get_employee_profile(client, user)["employee_id"] == admin_id
    with pytest.raises(BusinessPermissionError):
        get_employee_profile(client, user, other_manager)


def test_expense_category_filter_applied_before_limit(client) -> None:
    row = client.fetch_one(
        "SELECT employee_id FROM expense_claims WHERE category = %s "
        "ORDER BY expense_date DESC LIMIT 1",
        (ExpenseCategory.TRAVEL.value,),
    )
    assert row is not None
    user = load_user_context(client, row["employee_id"])

    travel = get_expense_claims(
        client,
        user,
        category=ExpenseCategory.TRAVEL,
        limit=1,
    )
    assert len(travel) == 1
    assert travel[0]["category"] == ExpenseCategory.TRAVEL.value

    expiration = get_expense_claims(
        client,
        user,
        category="office",
        limit=5,
    )
    assert all(item["category"] == ExpenseCategory.OFFICE.value for item in expiration)


def test_expense_summary_uses_decimal_and_latest_travel(client) -> None:
    row = client.fetch_one(
        "SELECT employee_id FROM expense_claims WHERE category = %s "
        "ORDER BY expense_date DESC LIMIT 1",
        (ExpenseCategory.TRAVEL.value,),
    )
    assert row is not None
    user = load_user_context(client, row["employee_id"])
    records = get_expense_claims(client, user, limit=20)
    summary = summarize_expense_claims(records)

    assert summary["count"] == len(records)
    assert Decimal(str(summary["total_amount_cny"])) == sum(
        Decimal(str(item["amount_cny"])) for item in records
    )
    latest_travel = summary["latest_travel"]
    assert latest_travel is not None
    assert latest_travel["expense_id"] == next(
        item["expense_id"]
        for item in records
        if item["category"] == ExpenseCategory.TRAVEL.value
    )
    assert latest_travel["amount_valid"] is True
    assert latest_travel["approved_valid"] is True
    assert latest_travel["cap_per_night_cny"] is not None


def test_load_user_context_validates_active_status() -> None:
    class FakeClient:
        def __init__(self, row):
            self.row = row

        def fetch_one(self, query, params):
            return self.row

    active = FakeClient(
        {
            "employee_id": "E0001",
            "role": "employee",
            "department": "hr",
            "status": "active",
        }
    )
    assert load_user_context(active, "E0001").employee_id == "E0001"

    inactive = FakeClient(
        {
            "employee_id": "E0001",
            "role": "employee",
            "department": "hr",
            "status": "terminated",
        }
    )
    with pytest.raises(BusinessIdentityInvalid):
        load_user_context(inactive, "E0001")

    with pytest.raises(BusinessRecordNotFound):
        load_user_context(FakeClient(None), "E0001")


def test_not_found_and_parameterized_target(client) -> None:
    manager_id = find_employee(client, "manager", "finance")
    user = load_user_context(client, manager_id)

    with pytest.raises(BusinessRecordNotFound):
        get_employee_profile(client, user, "E9999")
    with pytest.raises(BusinessRecordNotFound):
        get_leave_balance(client, user, year=1999)

    injection = "E0012' OR '1'='1"
    with pytest.raises((BusinessRecordNotFound, BusinessPermissionError)):
        get_employee_profile(client, user, injection)


def test_app_account_is_read_only(settings) -> None:
    assert settings.mysql_app_password is not None
    connection = pymysql.connect(
        host=settings.mysql_host,
        port=settings.mysql_port,
        user=settings.mysql_app_user,
        password=settings.mysql_app_password.get_secret_value(),
        database=settings.mysql_database,
        charset="utf8mb4",
        autocommit=True,
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) FROM employees")
            assert cursor.fetchone()[0] == 100
            for sql in (
                "DELETE FROM employees",
                "UPDATE employees SET full_name = full_name",
                (
                    "INSERT INTO employees "
                    "(employee_id, full_name, email, department, job_level, role, "
                    "hire_date, status) "
                    "VALUES ('X999', 'x', 'x@example.com', 'hr', 'P1', "
                    "'employee', '2026-01-01', 'active')"
                ),
            ):
                with pytest.raises(pymysql.MySQLError) as exc_info:
                    cursor.execute(sql)
                assert exc_info.value.args[0] == 1142
    finally:
        connection.close()
