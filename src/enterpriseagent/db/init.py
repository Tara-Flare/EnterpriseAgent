"""MySQL 初始化核心逻辑：建库、建表、导入数据与校验。"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pymysql
from pymysql.cursors import DictCursor

from enterpriseagent.config import Settings
from enterpriseagent.data_generation.business_data import load_business_data
from enterpriseagent.schemas.business import BusinessDataset

TABLES = {
    "employees": (
        (
            "employee_id, full_name, email, department, job_level, role, "
            "manager_id, hire_date, status"
        ),
        (
            "employee_id",
            "full_name",
            "email",
            "department",
            "job_level",
            "role",
            "manager_id",
            "hire_date",
            "status",
        ),
    ),
    "leave_balances": (
        "employee_id, year, total_days, used_days, remaining_days",
        ("employee_id", "year", "total_days", "used_days", "remaining_days"),
    ),
    "leave_records": (
        (
            "leave_id, employee_id, leave_type, start_date, end_date, days, "
            "status, submitted_date, reason"
        ),
        (
            "leave_id",
            "employee_id",
            "leave_type",
            "start_date",
            "end_date",
            "days",
            "status",
            "submitted_date",
            "reason",
        ),
    ),
    "expense_claims": (
        (
            "expense_id, employee_id, department, category, amount_cny, "
            "expense_date, submit_date, status, description, trip_city, "
            "trip_nights, accommodation_cap_cny, approved_amount_cny"
        ),
        (
            "expense_id",
            "employee_id",
            "department",
            "category",
            "amount_cny",
            "expense_date",
            "submit_date",
            "status",
            "description",
            "trip_city",
            "trip_nights",
            "accommodation_cap_cny",
            "approved_amount_cny",
        ),
    ),
    "approval_records": (
        (
            "approval_id, expense_id, approver_id, approver_role, status, "
            "decision_date, comment"
        ),
        (
            "approval_id",
            "expense_id",
            "approver_id",
            "approver_role",
            "status",
            "decision_date",
            "comment",
        ),
    ),
}


class MySQLInitError(RuntimeError):
    """数据库初始化或校验失败。"""


def _read_schema(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    lines = [
        line
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("--")
    ]
    statements = [statement.strip() for statement in "\n".join(lines).split(";")]
    return [statement for statement in statements if statement]


def _iter_dataset_rows(dataset: BusinessDataset) -> dict[str, list[dict[str, Any]]]:
    payload = dataset.model_dump(mode="json")
    return {
        "employees": payload["employees"],
        "leave_balances": payload["leave_balances"],
        "leave_records": payload["leave_records"],
        "expense_claims": payload["expense_claims"],
        "approval_records": payload["approvals"],
    }


def _insert_rows(
    cursor: pymysql.cursors.Cursor,
    table: str,
    rows: list[dict[str, Any]],
) -> int:
    columns, fields = TABLES[table]
    placeholders = ", ".join(f"%({field})s" for field in fields)
    query = f"INSERT IGNORE INTO {table} ({columns}) VALUES ({placeholders})"
    cursor.executemany(query, rows)
    return int(cursor.rowcount)


def _verify(
    cursor: pymysql.cursors.Cursor,
    dataset: BusinessDataset,
) -> dict[str, int]:
    expected = _iter_dataset_rows(dataset)
    counts: dict[str, int] = {}
    for table, rows in expected.items():
        id_field = "approval_id" if table == "approval_records" else (
            "employee_id" if table == "leave_balances" else (
                "leave_id" if table == "leave_records" else (
                    "expense_id" if table == "expense_claims" else "employee_id"
                )
            )
        )
        cursor.execute(f"SELECT COUNT(*) AS c FROM {table}")
        count = int(cursor.fetchone()["c"])
        counts[table] = count
        if count != len(rows):
            raise MySQLInitError(f"{table} 数量不一致：期望 {len(rows)}，实际 {count}")
        cursor.execute(f"SELECT {id_field} AS id FROM {table}")
        actual_ids = {row["id"] for row in cursor.fetchall()}
        expected_ids = {row[id_field] for row in rows}
        if actual_ids != expected_ids:
            missing = sorted(expected_ids - actual_ids)
            extra = sorted(actual_ids - expected_ids)
            raise MySQLInitError(
                f"{table} 记录 ID 不一致：missing={missing[:5]} extra={extra[:5]}"
            )

    orphan_checks = {
        "leave_balances_employee": (
            "SELECT COUNT(*) AS c FROM leave_balances lb "
            "LEFT JOIN employees e ON e.employee_id = lb.employee_id "
            "WHERE e.employee_id IS NULL"
        ),
        "leave_records_employee": (
            "SELECT COUNT(*) AS c FROM leave_records lr "
            "LEFT JOIN employees e ON e.employee_id = lr.employee_id "
            "WHERE e.employee_id IS NULL"
        ),
        "expense_claims_employee": (
            "SELECT COUNT(*) AS c FROM expense_claims ec "
            "LEFT JOIN employees e ON e.employee_id = ec.employee_id "
            "WHERE e.employee_id IS NULL"
        ),
        "approval_records_expense": (
            "SELECT COUNT(*) AS c FROM approval_records ar "
            "LEFT JOIN expense_claims ec ON ec.expense_id = ar.expense_id "
            "WHERE ec.expense_id IS NULL"
        ),
        "approval_records_approver": (
            "SELECT COUNT(*) AS c FROM approval_records ar "
            "LEFT JOIN employees e ON e.employee_id = ar.approver_id "
            "WHERE e.employee_id IS NULL"
        ),
    }
    for name, query in orphan_checks.items():
        cursor.execute(query)
        if int(cursor.fetchone()["c"]) != 0:
            raise MySQLInitError(f"外键关联校验失败：{name}")

    expected_amounts = {
        row["expense_id"]: (
            Decimal(str(row["amount_cny"])),
            Decimal(str(row["approved_amount_cny"])),
        )
        for row in expected["expense_claims"]
    }
    cursor.execute(
        "SELECT expense_id, amount_cny, approved_amount_cny FROM expense_claims"
    )
    for row in cursor.fetchall():
        expected_pair = expected_amounts.get(row["expense_id"])
        actual_pair = (
            Decimal(str(row["amount_cny"])),
            Decimal(str(row["approved_amount_cny"])),
        )
        if expected_pair != actual_pair:
            raise MySQLInitError(f"金额精度校验失败：{row['expense_id']}")
    return counts


def _create_app_user(
    cursor: pymysql.cursors.Cursor,
    settings: Settings,
) -> None:
    if settings.mysql_app_password is None:
        raise MySQLInitError("MYSQL_APP_PASSWORD 未配置")
    app_password = settings.mysql_app_password.get_secret_value()
    app_user = settings.mysql_app_user
    cursor.execute(
        "CREATE USER IF NOT EXISTS %s@'127.0.0.1' IDENTIFIED BY %s",
        (app_user, app_password),
    )
    cursor.execute(
        "ALTER USER %s@'127.0.0.1' IDENTIFIED BY %s",
        (app_user, app_password),
    )
    cursor.execute(
        f"GRANT SELECT ON `{settings.mysql_database}`.* TO %s@'127.0.0.1'",
        (app_user,),
    )


def init_database(
    settings: Settings,
    *,
    schema_path: Path,
    data_dir: Path,
) -> dict[str, Any]:
    if settings.mysql_init_password is None:
        raise MySQLInitError("MYSQL_INIT_PASSWORD 未配置")
    dataset = load_business_data(data_dir)
    schema_statements = _read_schema(schema_path)

    connection = pymysql.connect(
        host=settings.mysql_host,
        port=settings.mysql_port,
        user=settings.mysql_init_user,
        password=settings.mysql_init_password.get_secret_value(),
        charset="utf8mb4",
        cursorclass=DictCursor,
        connect_timeout=settings.mysql_connect_timeout,
        autocommit=False,
    )
    inserted: dict[str, int] = {}
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS `{settings.mysql_database}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
            connection.commit()
            connection.select_db(settings.mysql_database)
            for statement in schema_statements:
                cursor.execute(statement)
            connection.commit()

            connection.begin()
            rows_by_table = _iter_dataset_rows(dataset)
            for table in (
                "employees",
                "leave_balances",
                "leave_records",
                "expense_claims",
                "approval_records",
            ):
                inserted[table] = _insert_rows(cursor, table, rows_by_table[table])
            counts = _verify(cursor, dataset)
            connection.commit()

            _create_app_user(cursor, settings)
            connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

    return {
        "database": settings.mysql_database,
        "app_user": settings.mysql_app_user,
        "counts": counts,
        "inserted": inserted,
    }
