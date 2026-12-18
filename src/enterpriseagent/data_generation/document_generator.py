"""基于 LLM 的企业文档批量生成。

元数据由程序从文档目录与 company.yaml 注入，LLM 只生成章节正文。
新文档写入候选目录并标记为 draft，只有通过质量校验且经人工审核后
才能进入正式知识库。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import BaseModel

from enterpriseagent.data_generation.quality import validate_document
from enterpriseagent.data_generation.seed import render_document
from enterpriseagent.llm import LLMClient
from enterpriseagent.llm.exceptions import LLMError
from enterpriseagent.prompts.document_generation import build_document_messages
from enterpriseagent.schemas.catalog import (
    CatalogDocument,
    DocumentCatalog,
    load_document_catalog,
)
from enterpriseagent.schemas.company import (
    CompanyConfig,
    DepartmentId,
    load_company_config,
)
from enterpriseagent.schemas.document import (
    DocumentMetadata,
    DocumentStatus,
    EnterpriseDocument,
)
from enterpriseagent.schemas.generation import GeneratedDocumentBody
from enterpriseagent.schemas.llm import ChatMessage, StructuredLLMResponse

CANDIDATE_DISCLAIMER = (
    "本文件为 AI 辅助生成的候选文档，状态为 draft，待人工审核通过后"
    "方可作为正式知识库数据。本文件属于虚拟企业模拟数据。"
)

StructuredModel = TypeVar("StructuredModel", bound=BaseModel)


class LLMStructuredClient(Protocol):
    """生成器依赖的最小 LLM 客户端接口。"""

    def structured_chat(
        self,
        messages: Sequence[ChatMessage | Mapping[str, str]],
        response_model: type[StructuredModel],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> StructuredLLMResponse[StructuredModel]:
        """生成结构化输出。"""


@dataclass
class GenerationItem:
    """单份文档的生成结果。"""

    document_id: str
    status: str
    path: Path | None = None
    total_tokens: int = 0
    error: str | None = None


@dataclass
class BatchGenerationResult:
    """批量生成汇总。"""

    items: list[GenerationItem] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @property
    def counts(self) -> dict[str, int]:
        counts = {"generated": 0, "skipped": 0, "failed": 0}
        for item in self.items:
            counts[item.status] = counts.get(item.status, 0) + 1
        return counts

    @property
    def failures(self) -> list[GenerationItem]:
        return [item for item in self.items if item.status == "failed"]

    @property
    def ok(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict[str, object]:
        return {
            "counts": self.counts,
            "tokens": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
            },
            "items": [
                {
                    "document_id": item.document_id,
                    "status": item.status,
                    "path": str(item.path) if item.path else None,
                    "total_tokens": item.total_tokens,
                    "error": item.error,
                }
                for item in self.items
            ],
        }


def candidate_output_path(entry: CatalogDocument, output_dir: Path) -> Path:
    """计算候选文档输出路径。"""

    return (
        Path(output_dir)
        / entry.department.value
        / f"{entry.document_id}_v{entry.version}.md"
    )


def render_generated_document(
    company: CompanyConfig,
    entry: CatalogDocument,
    body: GeneratedDocumentBody,
) -> EnterpriseDocument:
    """将 LLM 生成的章节正文渲染为统一元数据的候选文档。"""

    if len(body.sections) != len(entry.planned_sections):
        raise ValueError(
            f"章节数量不匹配：期望 {len(entry.planned_sections)}，"
            f"实际 {len(body.sections)}"
        )

    lines = [f"# {entry.title}", ""]
    for heading, section in zip(entry.planned_sections, body.sections, strict=True):
        lines.extend([f"## {heading}", ""])
        for paragraph in section.paragraphs:
            lines.extend([paragraph.strip(), ""])
        if section.bullets:
            lines.extend(f"- {bullet.strip()}" for bullet in section.bullets)
            lines.append("")
    lines.extend([CANDIDATE_DISCLAIMER, ""])

    metadata = DocumentMetadata(
        document_id=entry.document_id,
        title=entry.title,
        department=entry.department,
        category=entry.category,
        version=entry.version,
        effective_date=company.travel.effective_date,
        status=DocumentStatus.DRAFT,
        allowed_roles=list(entry.allowed_roles),
        related_documents=list(entry.related_documents),
    )
    return EnterpriseDocument(metadata=metadata, content="\n".join(lines))


def _select_entries(
    catalog: DocumentCatalog,
    department: DepartmentId | None,
    limit: int | None,
) -> list[CatalogDocument]:
    if limit is not None and limit <= 0:
        raise ValueError("limit 必须大于 0")

    entries = [
        entry
        for entry in catalog.documents
        if not entry.seed and (department is None or entry.department == department)
    ]
    if limit is not None:
        entries = entries[:limit]
    return entries


def _write_new_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(content)


def _write_report(report_path: Path, result: BatchGenerationResult) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def generate_documents(
    config_path: Path,
    catalog_path: Path,
    output_dir: Path,
    *,
    department: DepartmentId | str | None = None,
    limit: int | None = None,
    client: LLMStructuredClient | None = None,
    report_path: Path | None = None,
) -> BatchGenerationResult:
    """按目录批量生成候选文档，支持部门过滤、数量限制与断点续跑。"""

    company = load_company_config(config_path)
    catalog = load_document_catalog(catalog_path)
    selected_department = (
        DepartmentId(department) if isinstance(department, str) else department
    )
    entries = _select_entries(catalog, selected_department, limit)
    llm = client or LLMClient()

    result = BatchGenerationResult()
    for entry in entries:
        path = candidate_output_path(entry, output_dir)
        if path.exists():
            result.items.append(
                GenerationItem(document_id=entry.document_id, status="skipped", path=path)
            )
            continue

        try:
            messages = build_document_messages(company, entry)
            response = llm.structured_chat(messages, GeneratedDocumentBody)
            result.prompt_tokens += response.usage.prompt_tokens
            result.completion_tokens += response.usage.completion_tokens
            result.total_tokens += response.usage.total_tokens

            document = render_generated_document(company, entry, response.data)
            issues = validate_document(
                document,
                entry,
                company,
                is_candidate=True,
            )
            if issues:
                message = "；".join(f"{issue.code}: {issue.message}" for issue in issues)
                result.items.append(
                    GenerationItem(
                        document_id=entry.document_id,
                        status="failed",
                        path=path,
                        total_tokens=response.usage.total_tokens,
                        error=f"质量校验未通过：{message}",
                    )
                )
                continue

            _write_new_file(path, render_document(document))
            result.items.append(
                GenerationItem(
                    document_id=entry.document_id,
                    status="generated",
                    path=path,
                    total_tokens=response.usage.total_tokens,
                )
            )
        except FileExistsError:
            result.items.append(
                GenerationItem(document_id=entry.document_id, status="skipped", path=path)
            )
        except (LLMError, OSError, ValueError) as exc:
            result.items.append(
                GenerationItem(
                    document_id=entry.document_id,
                    status="failed",
                    path=path,
                    error=str(exc),
                )
            )

    if report_path is not None:
        _write_report(report_path, result)
    return result

