"""企业事实引用解析。

`fact_refs` 使用点号路径引用 `CompanyConfig` 中的事实，例如
`policies.hr.probation_months` 或 `attendance.work_start`。
"""

from __future__ import annotations

from typing import Any

from enterpriseagent.schemas.company import CompanyConfig


def company_snapshot(company: CompanyConfig) -> dict[str, Any]:
    """将企业配置转换为可供路径解析的字典。"""

    return company.model_dump(mode="json")


def resolve_fact(snapshot: dict[str, Any], ref: str) -> Any:
    """按点号路径解析事实，路径不存在时抛出 KeyError。"""

    current: Any = snapshot
    for part in ref.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(f"企业配置中不存在事实引用：{ref}")
        current = current[part]
    return current


def format_fact(value: Any) -> str:
    """将事实值格式化为提示词与校验使用的文本。"""

    if isinstance(value, list):
        return "、".join(str(item) for item in value)
    if isinstance(value, bool):
        return "是" if value else "否"
    return str(value)
