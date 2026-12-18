"""候选文档人工审核批准流程。

批准操作只针对显式指定的文档编号。批准后：
- 在正式目录创建 active 文档，绝不覆盖已有正式文件；
- 保留原始候选文件；
- 追加 JSONL 审核记录，便于追溯。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from enterpriseagent.data_generation.document_generator import CANDIDATE_DISCLAIMER
from enterpriseagent.data_generation.quality import (
    load_document_file,
    validate_document,
)
from enterpriseagent.data_generation.seed import render_document
from enterpriseagent.schemas.catalog import CatalogDocument, load_document_catalog
from enterpriseagent.schemas.company import load_company_config
from enterpriseagent.schemas.document import DocumentStatus, EnterpriseDocument

APPROVED_DISCLAIMER = (
    "本文件已通过人工审核，作为正式知识库数据使用。"
    "本文件属于虚拟企业模拟数据。"
)


@dataclass
class ApprovalItem:
    """单份文档的批准结果。"""

    document_id: str
    status: str
    source_path: Path | None = None
    target_path: Path | None = None
    error: str | None = None


@dataclass
class ApprovalResult:
    """一次批准操作的结果。"""

    items: list[ApprovalItem] = field(default_factory=list)
    log_path: Path | None = None

    @property
    def counts(self) -> dict[str, int]:
        counts = {"approved": 0, "failed": 0}
        for item in self.items:
            counts[item.status] = counts.get(item.status, 0) + 1
        return counts

    @property
    def ok(self) -> bool:
        return all(item.status == "approved" for item in self.items)


def _document_paths(
    entry: CatalogDocument,
    candidates_dir: Path,
    documents_dir: Path,
) -> tuple[Path, Path]:
    filename = f"{entry.document_id}_v{entry.version}.md"
    source = Path(candidates_dir) / entry.department.value / filename
    target = Path(documents_dir) / entry.department.value / filename
    return source, target


def _build_approved_document(candidate: EnterpriseDocument) -> EnterpriseDocument:
    content = candidate.content
    if CANDIDATE_DISCLAIMER in content:
        content = content.replace(CANDIDATE_DISCLAIMER, APPROVED_DISCLAIMER)
    else:
        content = f"{content.rstrip()}\n\n{APPROVED_DISCLAIMER}\n"

    metadata = candidate.metadata.model_copy(update={"status": DocumentStatus.ACTIVE})
    return EnterpriseDocument(metadata=metadata, content=content)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _append_log(log_path: Path, record: dict[str, object]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_new_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(content)


def approve_documents(
    document_ids: Sequence[str],
    *,
    config_path: Path,
    catalog_path: Path,
    candidates_dir: Path,
    documents_dir: Path,
    log_path: Path,
    reviewer: str = "manual",
    note: str | None = None,
) -> ApprovalResult:
    """按显式文档编号批准候选文档并写入正式目录。"""

    normalized_ids: list[str] = []
    for document_id in document_ids:
        value = document_id.strip()
        if value and value not in normalized_ids:
            normalized_ids.append(value)
    if not normalized_ids:
        raise ValueError("必须至少指定一个文档编号")

    company = load_company_config(config_path)
    catalog = load_document_catalog(catalog_path)
    result = ApprovalResult(log_path=log_path)

    for document_id in normalized_ids:
        entry = catalog.by_id.get(document_id)
        if entry is None:
            result.items.append(
                ApprovalItem(
                    document_id=document_id,
                    status="failed",
                    error="文档编号不在 document_catalog.yaml 中",
                )
            )
            continue

        source, target = _document_paths(entry, candidates_dir, documents_dir)
        if target.exists():
            result.items.append(
                ApprovalItem(
                    document_id=document_id,
                    status="failed",
                    source_path=source,
                    target_path=target,
                    error="正式目录已存在同名文档，禁止覆盖",
                )
            )
            continue
        if not source.is_file():
            result.items.append(
                ApprovalItem(
                    document_id=document_id,
                    status="failed",
                    source_path=source,
                    target_path=target,
                    error="候选文档不存在",
                )
            )
            continue

        try:
            candidate = load_document_file(source)
            candidate_issues = validate_document(
                candidate,
                entry,
                company,
                is_candidate=True,
            )
            if candidate_issues:
                message = "；".join(
                    f"{issue.code}: {issue.message}" for issue in candidate_issues
                )
                result.items.append(
                    ApprovalItem(
                        document_id=document_id,
                        status="failed",
                        source_path=source,
                        target_path=target,
                        error=f"候选文档质量校验未通过：{message}",
                    )
                )
                continue

            approved = _build_approved_document(candidate)
            approved_issues = validate_document(
                approved,
                entry,
                company,
                is_candidate=False,
            )
            if approved_issues:
                message = "；".join(
                    f"{issue.code}: {issue.message}" for issue in approved_issues
                )
                result.items.append(
                    ApprovalItem(
                        document_id=document_id,
                        status="failed",
                        source_path=source,
                        target_path=target,
                        error=f"批准后文档校验未通过：{message}",
                    )
                )
                continue

            rendered = render_document(approved)
            _write_new_file(target, rendered)
            try:
                _append_log(
                    log_path,
                    {
                        "document_id": document_id,
                        "version": entry.version,
                        "reviewer": reviewer,
                        "note": note,
                        "approved_at": datetime.now(UTC).isoformat(),
                        "source_path": str(source),
                        "target_path": str(target),
                        "source_sha256": _sha256_bytes(source.read_bytes()),
                        "approved_sha256": _sha256_bytes(rendered.encode("utf-8")),
                    },
                )
            except OSError:
                target.unlink(missing_ok=True)
                raise
            result.items.append(
                ApprovalItem(
                    document_id=document_id,
                    status="approved",
                    source_path=source,
                    target_path=target,
                )
            )
        except FileExistsError:
            result.items.append(
                ApprovalItem(
                    document_id=document_id,
                    status="failed",
                    source_path=source,
                    target_path=target,
                    error="正式目录已存在同名文档，禁止覆盖",
                )
            )
        except (OSError, ValueError) as exc:
            result.items.append(
                ApprovalItem(
                    document_id=document_id,
                    status="failed",
                    source_path=source,
                    target_path=target,
                    error=str(exc),
                )
            )

    return result
