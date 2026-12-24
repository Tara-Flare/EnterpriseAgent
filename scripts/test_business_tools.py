"""业务只读工具验证脚本（开发/CLI 身份）。"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from typing import Any

from enterpriseagent.config import get_settings
from enterpriseagent.db.client import DatabaseError, MySQLClient
from enterpriseagent.tools.business import (
    BusinessPermissionError,
    BusinessRecordNotFound,
    BusinessToolError,
    UserContext,
    get_approval_status,
    get_employee_profile,
    get_expense_claims,
    get_leave_balance,
    get_leave_records,
    load_user_context,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="验证企业业务只读工具")
    parser.add_argument("--employee-id", required=True, help="可信开发身份员工编号")
    parser.add_argument("--target-employee-id", default=None, help="待验证的目标员工")
    parser.add_argument("--expense-id", default=None, help="待验证的报销编号")
    parser.add_argument("--limit", type=int, default=5)
    return parser.parse_args(argv)


def run_tool(name: str, func: Callable[[], Any]) -> dict[str, Any]:
    try:
        return {"tool": name, "status": "ok", "data": func()}
    except BusinessPermissionError as error:
        return {"tool": name, "status": "denied", "error": str(error)}
    except BusinessRecordNotFound as error:
        return {"tool": name, "status": "not_found", "error": str(error)}
    except BusinessToolError as error:
        return {"tool": name, "status": "error", "error": str(error)}
    except DatabaseError as error:
        return {"tool": name, "status": "database_error", "error": str(error)}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    with MySQLClient(settings) as client:
        user: UserContext = load_user_context(client, args.employee_id)
        target = args.target_employee_id or args.employee_id
        results = [
            run_tool(
                "get_employee_profile",
                lambda: get_employee_profile(client, user),
            ),
            run_tool(
                "get_leave_balance",
                lambda: get_leave_balance(client, user),
            ),
            run_tool(
                "get_leave_records",
                lambda: get_leave_records(client, user, limit=args.limit),
            ),
            run_tool(
                "get_expense_claims",
                lambda: get_expense_claims(client, user, limit=args.limit),
            ),
        ]
        expense_id = args.expense_id
        if expense_id is None:
            expenses = get_expense_claims(client, user, limit=1)
            expense_id = expenses[0]["expense_id"] if expenses else None
        if expense_id:
            results.append(
                run_tool(
                    "get_approval_status",
                    lambda: get_approval_status(client, user, expense_id),
                )
            )
        if target != user.employee_id:
            results.extend(
                [
                    run_tool(
                        "target_get_employee_profile",
                        lambda: get_employee_profile(client, user, target),
                    ),
                    run_tool(
                        "target_get_leave_balance",
                        lambda: get_leave_balance(client, user, target),
                    ),
                    run_tool(
                        "target_get_expense_claims",
                        lambda: get_expense_claims(client, user, target, limit=args.limit),
                    ),
                ]
            )
        payload = {
            "identity": {
                "employee_id": user.employee_id,
                "role": user.role.value,
                "department": user.department.value if user.department else None,
            },
            "target_employee_id": target,
            "results": results,
        }
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
