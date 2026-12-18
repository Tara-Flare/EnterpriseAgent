"""企业文档数据质量校验。

Pydantic Schema 只保证字段结构合法，本模块额外检查元数据一致性、
文档去重、关联关系、权限范围以及可自动核对的业务事实。
语义层面的完整事实正确性仍需人工审核。
"""

from __future__ import annotations

import hashlib
import itertools
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from enterpriseagent.data_generation.facts import (
    company_snapshot,
    format_fact,
    resolve_fact,
)
from enterpriseagent.schemas.catalog import (
    CatalogDocument,
    DocumentCatalog,
    FactScope,
)
from enterpriseagent.schemas.company import CompanyConfig
from enterpriseagent.schemas.document import DocumentStatus, EnterpriseDocument

MIN_CONTENT_LENGTH = 150
CANDIDATE_MARKER = "待人工审核"
PLACEHOLDER_PATTERNS = (
    "待补充",
    "TODO",
    "todo",
    "XXX",
    "示例占位",
    "作为AI",
    "作为一个AI",
)
TEMPLATE_ARTIFACT_PATTERN = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")


@dataclass(frozen=True)
class QualityIssue:
    """单条质量问题。"""

    document_id: str
    code: str
    message: str


@dataclass
class QualityReport:
    """一次文档质量校验的结果。"""

    checked: int
    issues: list[QualityIssue] = field(default_factory=list)
    pending_review: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, object]:
        return {
            "checked": self.checked,
            "ok": self.ok,
            "pending_review": self.pending_review,
            "issues": [
                {
                    "document_id": issue.document_id,
                    "code": issue.code,
                    "message": issue.message,
                }
                for issue in self.issues
            ],
        }


def parse_markdown_document(text: str) -> EnterpriseDocument:
    """解析带 YAML Front Matter 的 Markdown 文档。"""

    if not text.startswith("---\n"):
        raise ValueError("文档必须以 YAML Front Matter 开头")
    parts = text.split("---\n", 2)
    if len(parts) != 3:
        raise ValueError("文档 Front Matter 格式不完整")

    raw = yaml.safe_load(parts[1])
    if not isinstance(raw, dict):
        raise TypeError("文档 Front Matter 必须是映射结构")
    return EnterpriseDocument.model_validate(
        {"metadata": raw, "content": parts[2]}
    )


def load_document_file(path: Path) -> EnterpriseDocument:
    """从文件加载并校验企业文档。"""

    return parse_markdown_document(path.read_text(encoding="utf-8"))


def scan_markdown_files(directory: Path) -> list[Path]:
    """递归扫描目录下的 Markdown 文件。"""

    if not directory.is_dir():
        return []
    return sorted(directory.rglob("*.md"))


def _contains_fact(content: str, value: object) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, int):
        normalized = content.replace(",", "")
        return re.search(rf"(?<!\d){value}(?!\d)", normalized) is not None
    return str(value) in content


def _clean_node(segment: str) -> str:
    cells = [cell.strip() for cell in segment.split("|") if cell.strip()]
    text = cells[-1] if cells else segment
    text = text.split("：")[-1].split(":")[-1]
    text = re.sub(r"^[\s>*`#\-]+", "", text)
    text = re.sub(r"[\s>*`#\-。，,.;；]+$", "", text)
    return text.strip()


def _check_travel_facts(
    document: EnterpriseDocument,
    company: CompanyConfig,
) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    document_id = document.metadata.document_id
    content = document.content

    expected_order = [group.id for group in company.job_level_groups]
    for city, standards in company.travel.accommodation_standards.items():
        pattern = re.compile(rf"^\|\s*{re.escape(city)}\s*\|(.+)\|\s*$", re.MULTILINE)
        for match in pattern.finditer(content):
            cells = [cell.strip() for cell in match.group(1).split("|") if cell.strip()]
            actual: list[int | None] = []
            for cell in cells:
                amounts = [int(value) for value in re.findall(r"\d+", cell)]
                actual.append(amounts[0] if len(amounts) == 1 else None)
            expected: list[int | None] = [standards[group_id] for group_id in expected_order]
            if actual != expected:
                issues.append(
                    QualityIssue(
                        document_id=document_id,
                        code="business.accommodation",
                        message=(
                            f"{city} 住宿标准必须按职级逐项匹配，"
                            "不能仅比较金额集合"
                        ),
                    )
                )

    known_nodes: set[str] = set()
    allowed_pairs: set[tuple[str, str]] = set()
    for flow in company.travel.approval_flows.values():
        known_nodes.update(flow)
        allowed_pairs.update(itertools.pairwise(flow))

    for line in content.splitlines():
        if not any(arrow in line for arrow in ("→", "->", "➔")):
            continue
        segments = re.split(r"\s*(?:→|->|➔)\s*", line)
        nodes = [_clean_node(segment) for segment in segments]
        for left, right in itertools.pairwise(nodes):
            if left in known_nodes and right in known_nodes and (left, right) not in allowed_pairs:
                issues.append(
                    QualityIssue(
                        document_id=document_id,
                        code="business.approval",
                        message=f"审批节点组合不符合 company.yaml：{left} → {right}",
                    )
                )
    return issues


def _check_attendance_facts(
    document: EnterpriseDocument,
    company: CompanyConfig,
) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    start = company.attendance.work_start.strftime("%H:%M")
    end = company.attendance.work_end.strftime("%H:%M")
    if start not in document.content:
        issues.append(
            QualityIssue(
                document_id=document.metadata.document_id,
                code="business.attendance",
                message=f"考勤文档缺少配置的上班时间 {start}",
            )
        )
    if end not in document.content:
        issues.append(
            QualityIssue(
                document_id=document.metadata.document_id,
                code="business.attendance",
                message=f"考勤文档缺少配置的下班时间 {end}",
            )
        )
    return issues


def _has_section(content: str, section: str) -> bool:
    """章节标题允许可选的“一、”或“1.”前缀。"""

    pattern = (
        rf"^##\s*(?:[0-9]+[.、]?\s*|[一二三四五六七八九十]+、\s*)?"
        rf"{re.escape(section)}\s*$"
    )
    return re.search(pattern, content, re.MULTILINE) is not None


def _check_content(
    document: EnterpriseDocument,
    entry: CatalogDocument,
    *,
    is_candidate: bool,
) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    document_id = document.metadata.document_id
    content = document.content.strip()

    if len(content) < MIN_CONTENT_LENGTH:
        issues.append(
            QualityIssue(
                document_id=document_id,
                code="content.too_short",
                message=f"正文长度不足 {MIN_CONTENT_LENGTH} 字",
            )
        )

    first_line = content.splitlines()[0].strip() if content else ""
    if first_line != f"# {entry.title}":
        issues.append(
            QualityIssue(
                document_id=document_id,
                code="content.title",
                message="正文首行标题与目录标题不一致",
            )
        )

    for section in entry.planned_sections:
        if not _has_section(content, section):
            issues.append(
                QualityIssue(
                    document_id=document_id,
                    code="content.section",
                    message=f"缺少规划章节：{section}",
                )
            )

    for placeholder in PLACEHOLDER_PATTERNS:
        if placeholder in content:
            issues.append(
                QualityIssue(
                    document_id=document_id,
                    code="content.placeholder",
                    message=f"正文包含占位或非正式内容：{placeholder}",
                )
            )

    artifacts = sorted(set(TEMPLATE_ARTIFACT_PATTERN.findall(content)))
    for artifact in artifacts:
        issues.append(
            QualityIssue(
                document_id=document_id,
                code="content.template_artifact",
                message=f"正文包含模板变量名：{artifact}",
            )
        )

    if is_candidate and CANDIDATE_MARKER not in content:
        issues.append(
            QualityIssue(
                document_id=document_id,
                code="content.review_marker",
                message="候选文档缺少待人工审核标记",
            )
        )
    return issues


def validate_document(
    document: EnterpriseDocument,
    entry: CatalogDocument,
    company: CompanyConfig,
    *,
    is_candidate: bool,
) -> list[QualityIssue]:
    """校验单份文档的元数据、结构与可自动核对的事实。"""

    issues: list[QualityIssue] = []
    metadata = document.metadata
    document_id = metadata.document_id
    expected_status = DocumentStatus.DRAFT if is_candidate else DocumentStatus.ACTIVE

    metadata_checks: tuple[tuple[bool, str, str], ...] = (
        (metadata.document_id == entry.document_id, "metadata.id", "文档编号"),
        (metadata.title == entry.title, "metadata.title", "文档标题"),
        (metadata.department == entry.department, "metadata.department", "所属部门"),
        (metadata.category == entry.category, "metadata.category", "文档类别"),
        (metadata.version == entry.version, "metadata.version", "文档版本"),
        (
            metadata.allowed_roles == entry.allowed_roles,
            "metadata.roles",
            "允许角色",
        ),
        (
            metadata.related_documents == entry.related_documents,
            "metadata.relations",
            "关联文档",
        ),
        (
            metadata.effective_date == company.travel.effective_date,
            "metadata.effective_date",
            "生效日期",
        ),
        (metadata.status == expected_status, "metadata.status", "文档状态"),
    )
    for passed, code, label in metadata_checks:
        if not passed:
            issues.append(
                QualityIssue(
                    document_id=document_id,
                    code=code,
                    message=f"{label}与目录或企业配置不一致",
                )
            )

    company_roles = set(company.roles)
    if not set(metadata.allowed_roles).issubset(company_roles):
        issues.append(
            QualityIssue(
                document_id=document_id,
                code="permission.roles",
                message="allowed_roles 超出企业合法角色范围",
            )
        )

    issues.extend(_check_content(document, entry, is_candidate=is_candidate))

    snapshot = company_snapshot(company)
    for ref in entry.fact_refs:
        try:
            value = resolve_fact(snapshot, ref)
        except KeyError:
            issues.append(
                QualityIssue(
                    document_id=document_id,
                    code="fact.ref_missing",
                    message=f"企业配置缺少事实引用：{ref}",
                )
            )
            continue
        values = value if isinstance(value, list) else [value]
        for item in values:
            if not _contains_fact(document.content, item):
                issues.append(
                    QualityIssue(
                        document_id=document_id,
                        code="fact.value_missing",
                        message=f"正文未包含配置事实 {ref}={format_fact(item)}",
                    )
                )

    scopes = set(entry.fact_scopes)
    if FactScope.TRAVEL in scopes:
        issues.extend(_check_travel_facts(document, company))
    if FactScope.ATTENDANCE in scopes:
        issues.extend(_check_attendance_facts(document, company))
    return issues


def _content_hash(document: EnterpriseDocument) -> str:
    normalized = re.sub(r"\s+", "", document.content)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def prepare_validation_documents(
    formal_documents: Sequence[EnterpriseDocument],
    candidate_documents: Sequence[EnterpriseDocument],
) -> tuple[list[EnterpriseDocument], set[str]]:
    """合并正式与候选文档；已批准的候选副本不再参与重复校验或待审核统计。"""

    formal_ids = {document.metadata.document_id for document in formal_documents}
    selected_candidates = [
        document
        for document in candidate_documents
        if document.metadata.document_id not in formal_ids
    ]
    return (
        [*formal_documents, *selected_candidates],
        {document.metadata.document_id for document in selected_candidates},
    )


def validate_corpus(
    documents: Sequence[EnterpriseDocument],
    catalog: DocumentCatalog,
    company: CompanyConfig,
    *,
    candidate_ids: Iterable[str] = (),
) -> QualityReport:
    """校验一组文档，包括跨文档去重与关联关系。"""

    issues: list[QualityIssue] = []
    candidate_set = set(candidate_ids)
    catalog_map = catalog.by_id

    id_counts: dict[str, int] = {}
    title_counts: dict[str, int] = {}
    content_hashes: dict[str, str] = {}

    for document in documents:
        metadata = document.metadata
        id_counts[metadata.document_id] = id_counts.get(metadata.document_id, 0) + 1
        title_counts[metadata.title] = title_counts.get(metadata.title, 0) + 1

        content_hash = _content_hash(document)
        if content_hash in content_hashes:
            issues.append(
                QualityIssue(
                    document_id=metadata.document_id,
                    code="duplicate.content",
                    message=f"与文档 {content_hashes[content_hash]} 正文重复",
                )
            )
        else:
            content_hashes[content_hash] = metadata.document_id

    for document_id, count in id_counts.items():
        if count > 1:
            issues.append(
                QualityIssue(
                    document_id=document_id,
                    code="duplicate.id",
                    message=f"文档编号出现 {count} 次",
                )
            )

    for title, count in title_counts.items():
        if count > 1:
            issues.append(
                QualityIssue(
                    document_id=title,
                    code="duplicate.title",
                    message=f"文档标题重复出现 {count} 次",
                )
            )

    for document in documents:
        document_id = document.metadata.document_id
        entry = catalog_map.get(document_id)
        if entry is None:
            issues.append(
                QualityIssue(
                    document_id=document_id,
                    code="metadata.not_in_catalog",
                    message="文档编号不在 document_catalog.yaml 中",
                )
            )
            continue
        issues.extend(
            validate_document(
                document,
                entry,
                company,
                is_candidate=document_id in candidate_set,
            )
        )

    pending = sorted(
        document.metadata.document_id
        for document in documents
        if document.metadata.document_id in candidate_set
    )
    return QualityReport(checked=len(documents), issues=issues, pending_review=pending)
