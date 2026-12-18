"""企业制度文档生成提示词。"""

from __future__ import annotations

import json
from typing import Any

from enterpriseagent.data_generation.facts import (
    company_snapshot,
    format_fact,
    resolve_fact,
)
from enterpriseagent.schemas.catalog import CatalogDocument, FactScope
from enterpriseagent.schemas.company import CompanyConfig
from enterpriseagent.schemas.llm import ChatMessage, ChatRole

SYSTEM_PROMPT = """你是星辰科技（StarTech）企业知识库的正式文档撰写助手。

必须遵守以下规则：
1. 只使用用户提供的企业事实，禁止编造金额、天数、比例、时间、审批节点或制度版本。
2. “必须出现的事实”中的每个值都必须在正文中原样出现。
3. 不要输出文档编号、版本、权限、状态等元数据，这些字段由系统控制。
4. 文档属于虚拟企业模拟数据，禁止写入真实个人信息、密钥或外部链接。
5. 使用简体中文和正式制度语气，内容具体、可执行，避免空泛表述。
6. 严格按照给定章节顺序输出 sections，数量必须与规划章节完全一致，不得合并、新增或删除章节。
7. 每个章节至少包含 1 段正文；合适时可使用要点列表。
8. 禁止在正文中出现任何英文配置字段名、变量名或下划线标识符，例如 policies.*、*_cny、*_days；必须使用中文业务名称表达。"""


def _build_context(company: CompanyConfig, entry: CatalogDocument) -> dict[str, Any]:
    snapshot = company_snapshot(company)
    context: dict[str, Any] = {
        "company": snapshot["company"],
        "departments": snapshot["departments"],
        "job_level_groups": snapshot["job_level_groups"],
        "roles": snapshot["roles"],
        "permissions": snapshot["permissions"],
        "department_policies": snapshot["policies"][entry.department.value],
    }
    scopes = set(entry.fact_scopes)
    if FactScope.TRAVEL in scopes:
        context["travel"] = snapshot["travel"]
    if FactScope.ATTENDANCE in scopes:
        context["attendance"] = snapshot["attendance"]
    return context


def _build_facts(company: CompanyConfig, entry: CatalogDocument) -> dict[str, str]:
    snapshot = company_snapshot(company)
    return {
        ref: format_fact(resolve_fact(snapshot, ref)) for ref in entry.fact_refs
    }


def build_document_messages(
    company: CompanyConfig,
    entry: CatalogDocument,
) -> list[ChatMessage]:
    """根据企业配置与目录项构建结构化文档生成消息。"""

    context = _build_context(company, entry)
    facts = _build_facts(company, entry)

    sections_text = "\n".join(
        f"{index}. {section}"
        for index, section in enumerate(entry.planned_sections, start=1)
    )
    key_points_text = (
        "\n".join(f"- {point}" for point in entry.key_points)
        if entry.key_points
        else "- 无额外要点"
    )
    facts_text = (
        "\n".join(f"- {value}" for value in facts.values())
        if facts
        else "- 无额外数值事实，但仍不得编造任何业务数据"
    )

    user_prompt = f"""请生成以下企业制度文档的正文。

文档标题：{entry.title}
所属部门：{entry.department.value}
文档类别：{entry.category.value}
文档主题：{entry.topic}
目标读者：{entry.audience}

规划章节（严格按顺序，共 {len(entry.planned_sections)} 个，标题由系统写入）：
{sections_text}

章节要点：
{key_points_text}

企业事实（JSON）：
{json.dumps(context, ensure_ascii=False, indent=2, default=str)}

必须出现的事实（数值与文本必须原样出现）：
{facts_text}

输出要求：
- sections 数量必须等于 {len(entry.planned_sections)}，顺序与规划章节一致。
- 每个 section 提供 paragraphs（至少 1 段）和 bullets（可为空数组）。
- 不要输出章节标题、文档标题或任何元数据，只输出章节正文。
- 不得出现“待补充”“TODO”“示例占位”等占位内容。
- 全部内容必须与给定企业事实一致。"""

    return [
        ChatMessage(role=ChatRole.SYSTEM, content=SYSTEM_PROMPT),
        ChatMessage(role=ChatRole.USER, content=user_prompt),
    ]
