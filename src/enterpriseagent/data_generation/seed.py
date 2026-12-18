"""企业基础文档的确定性生成。

本模块不调用 LLM、不引入随机数，所有业务数值与流程均来自经过校验的
`CompanyConfig`。生成结果可重复：相同配置与输出目录会产生完全相同的文件。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from enterpriseagent.schemas.company import (
    CompanyConfig,
    DepartmentId,
    JobLevelGroupConfig,
    load_company_config,
)
from enterpriseagent.schemas.document import (
    DocumentCategory,
    DocumentMetadata,
    DocumentStatus,
    EnterpriseDocument,
)


class SeedGenerationError(RuntimeError):
    """生成过程中出现冲突或失败时抛出。"""

    def __init__(self, message: str, summary: GenerationSummary) -> None:
        super().__init__(message)
        self.summary = summary


@dataclass
class GenerationSummary:
    """一次生成任务的统计结果。"""

    generated: list[Path] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)
    conflicts: list[Path] = field(default_factory=list)
    failures: list[tuple[Path, str]] = field(default_factory=list)

    @property
    def counts(self) -> dict[str, int]:
        return {
            "generated": len(self.generated),
            "skipped": len(self.skipped),
            "conflicts": len(self.conflicts),
            "failed": len(self.failures),
        }

    @property
    def has_issues(self) -> bool:
        return bool(self.conflicts or self.failures)


def _level_range(group: JobLevelGroupConfig) -> str:
    """返回职级组的起止范围，例如 P1-P3。"""

    ordered = sorted(group.levels, key=lambda level: int(level[1:]))
    return f"{ordered[0]}-{ordered[-1]}"


def _travel_effective_date(config: CompanyConfig) -> str:
    return config.travel.effective_date.isoformat()


def _base_metadata(
    config: CompanyConfig,
    *,
    document_id: str,
    title: str,
    department: DepartmentId,
    category: DocumentCategory,
    version: str,
    related_documents: list[str],
) -> DocumentMetadata:
    return DocumentMetadata(
        document_id=document_id,
        title=title,
        department=department,
        category=category,
        version=version,
        effective_date=config.travel.effective_date,
        status=DocumentStatus.ACTIVE,
        allowed_roles=list(config.roles),
        related_documents=related_documents,
    )


def _build_hr_document(config: CompanyConfig) -> EnterpriseDocument:
    company_name = config.company.name_zh
    lines = [
        "# 员工职级管理制度",
        "",
        "## 一、制度目的",
        "",
        (
            f"本制度用于规范{company_name}员工职级划分与职级应用，"
            "为差旅标准、审批流程和业务数据访问范围提供统一依据。"
        ),
        "",
        "## 二、员工职级划分",
        "",
        (
            f"{company_name}职级体系共设 8 个职级，划分为 "
            f"{len(config.job_level_groups)} 个职级组："
        ),
        "",
        "| 职级组 | 职级范围 | 包含职级 |",
        "| --- | --- | --- |",
    ]
    for group in config.job_level_groups:
        levels = "、".join(group.levels)
        lines.append(f"| {group.name} | {_level_range(group)} | {levels} |")

    lines.extend(
        [
            "",
            "## 三、职级应用",
            "",
            "- 职级用于确定员工出差住宿报销标准。",
            "- 职级用于确定出差审批流程。",
            "- 职级用于界定员工在系统中的业务数据访问范围。",
            "",
            (
                "具体住宿标准与审批流程分别以《差旅费用管理制度》（FIN-001）"
                "和《出差审批管理制度》（ADM-001）为准。"
            ),
            "",
            "## 四、制度依据",
            "",
            "- 《差旅费用管理制度》（FIN-001）",
            "- 《出差审批管理制度》（ADM-001）",
            "",
            "## 五、附则",
            "",
            f"本制度自 {_travel_effective_date(config)} 起生效。",
            "",
            "本制度属于虚拟企业模拟数据。",
        ]
    )

    return EnterpriseDocument(
        metadata=_base_metadata(
            config,
            document_id="HR-001",
            title="员工职级管理制度",
            department=DepartmentId.HR,
            category=DocumentCategory.POLICY,
            version="1.0",
            related_documents=["FIN-001"],
        ),
        content="\n".join(lines),
    )


def _build_admin_document(config: CompanyConfig) -> EnterpriseDocument:
    lines = [
        "# 出差审批管理制度",
        "",
        "## 一、出差申请要求",
        "",
        "员工出差前应提交出差申请，说明出差事由、出差地点、起止日期及预计费用。",
        "出差申请须按照本人职级对应的审批流程完成审批后，方可出行。",
        "未完成审批的出差费用，公司有权不予报销。",
        "",
        "## 二、职级对应审批流程",
        "",
        "| 职级组 | 职级范围 | 审批节点 |",
        "| --- | --- | --- |",
    ]
    for group in config.job_level_groups:
        flow = " → ".join(config.travel.approval_flows[group.id])
        lines.append(f"| {group.name} | {_level_range(group)} | {flow} |")

    lines.extend(
        [
            "",
            "## 三、制度依据",
            "",
            (
                "本制度与《员工职级管理制度》（HR-001）和"
                "《差旅费用管理制度》（FIN-001）配套执行。"
            ),
            "",
            "## 四、附则",
            "",
            f"本制度自 {_travel_effective_date(config)} 起生效。",
            "",
            "本制度属于虚拟企业模拟数据。",
        ]
    )

    return EnterpriseDocument(
        metadata=_base_metadata(
            config,
            document_id="ADM-001",
            title="出差审批管理制度",
            department=DepartmentId.ADMIN,
            category=DocumentCategory.POLICY,
            version="1.0",
            related_documents=["HR-001"],
        ),
        content="\n".join(lines),
    )


def _build_finance_document(config: CompanyConfig) -> EnterpriseDocument:
    lines = [
        "# 差旅费用管理制度",
        "",
        "## 一、制度目的",
        "",
        (
            "为规范公司差旅费用管理、明确住宿报销标准与审批要求，"
            "确保费用真实合理，特制定本制度。"
        ),
        "",
        "## 二、住宿标准",
        "",
        f"住宿报销标准单位为 {config.company.currency} 元/晚，具体如下：",
        "",
        "| 城市 | "
        + " | ".join(
            f"{group.name}（{_level_range(group)}）"
            for group in config.job_level_groups
        )
        + " |",
        "| --- | " + " | ".join("---" for _ in config.job_level_groups) + " |",
    ]
    for city, standards in config.travel.accommodation_standards.items():
        amounts = " | ".join(
            str(standards[group.id]) for group in config.job_level_groups
        )
        lines.append(f"| {city} | {amounts} |")

    lines.extend(
        [
            "",
            "## 三、金额计算规则",
            "",
            *[f"- {rule}" for rule in config.travel.calculation_rules],
            "",
            "## 四、出差审批",
            "",
            "住宿费用报销以已完成审批的出差申请为前提，各职级审批流程如下：",
            "",
            "| 职级组 | 审批节点 |",
            "| --- | --- |",
        ]
    )
    for group in config.job_level_groups:
        flow = " → ".join(config.travel.approval_flows[group.id])
        lines.append(f"| {group.name} | {flow} |")

    lines.extend(
        [
            "",
            "## 五、报销材料",
            "",
            *[f"- {material}" for material in config.travel.reimbursement_materials],
            "",
            "## 六、附则",
            "",
            (
                f"本制度版本为 {config.travel.version}，"
                f"自 {_travel_effective_date(config)} 起生效。"
            ),
            "",
            "本制度属于虚拟企业模拟数据。",
        ]
    )

    return EnterpriseDocument(
        metadata=_base_metadata(
            config,
            document_id="FIN-001",
            title="差旅费用管理制度",
            department=DepartmentId.FINANCE,
            category=DocumentCategory.POLICY,
            version=config.travel.version,
            related_documents=["HR-001", "ADM-001"],
        ),
        content="\n".join(lines),
    )


def build_seed_documents(config: CompanyConfig) -> list[EnterpriseDocument]:
    """根据企业配置构建三份核心制度文档。"""

    return [
        _build_hr_document(config),
        _build_admin_document(config),
        _build_finance_document(config),
    ]


def validate_document_relations(
    documents: Sequence[EnterpriseDocument],
) -> None:
    """校验文档编号唯一且所有关联文档均已生成。"""

    document_ids = [document.metadata.document_id for document in documents]
    if len(document_ids) != len(set(document_ids)):
        raise ValueError("文档编号不能重复")

    known_ids = set(document_ids)
    for document in documents:
        for related in document.metadata.related_documents:
            if related not in known_ids:
                raise ValueError(
                    f"文档 {document.metadata.document_id} 关联的文档 {related} 不存在"
                )


def render_document(document: EnterpriseDocument) -> str:
    """将文档渲染为带 YAML Front Matter 的 Markdown 文本。"""

    metadata = document.metadata.model_dump(mode="json")
    front_matter = yaml.safe_dump(
        metadata,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    ).strip()
    return f"---\n{front_matter}\n---\n\n{document.content.strip()}\n"


def document_output_path(document: EnterpriseDocument, output_dir: Path) -> Path:
    """根据文档元数据计算输出路径。"""

    metadata = document.metadata
    return (
        Path(output_dir)
        / metadata.department.value
        / f"{metadata.document_id}_v{metadata.version}.md"
    )


def save_documents(
    documents: Sequence[EnterpriseDocument],
    output_dir: Path,
) -> GenerationSummary:
    """保存文档，已存在相同内容时跳过、不同内容时记录冲突。"""

    summary = GenerationSummary()
    for document in documents:
        try:
            path = document_output_path(document, output_dir)
            path.parent.mkdir(parents=True, exist_ok=True)
            rendered = render_document(document)

            if path.exists():
                existing = path.read_text(encoding="utf-8")
                if existing == rendered:
                    summary.skipped.append(path)
                else:
                    summary.conflicts.append(path)
                continue

            path.write_text(rendered, encoding="utf-8")
            summary.generated.append(path)
        except OSError as exc:
            target = document_output_path(document, output_dir)
            summary.failures.append((target, str(exc)))

    return summary


def _issue_message(summary: GenerationSummary) -> str:
    parts: list[str] = []
    if summary.conflicts:
        conflicts = "、".join(str(path) for path in summary.conflicts)
        parts.append(f"检测到 {len(summary.conflicts)} 个内容冲突文件：{conflicts}")
    if summary.failures:
        failures = "；".join(f"{path}（{message}）" for path, message in summary.failures)
        parts.append(f"{len(summary.failures)} 个文件写入失败：{failures}")
    return "；".join(parts)


def generate_seed_documents(
    config_path: Path,
    output_dir: Path,
) -> GenerationSummary:
    """加载配置、构建并保存文档，返回生成统计。

    存在冲突或写入失败时抛出 `SeedGenerationError`，异常对象保留统计结果。
    """

    config = load_company_config(config_path)
    documents = build_seed_documents(config)
    validate_document_relations(documents)
    summary = save_documents(documents, output_dir)

    if summary.has_issues:
        raise SeedGenerationError(_issue_message(summary), summary)
    return summary
