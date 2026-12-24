"""正式知识库文档加载。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from enterpriseagent.data_generation.quality import (
    load_document_file,
    scan_markdown_files,
)
from enterpriseagent.schemas.document import DocumentStatus, EnterpriseDocument


@dataclass(frozen=True)
class LoadedDocument:
    document: EnterpriseDocument
    source_path: Path


@dataclass(frozen=True)
class LoaderIssue:
    path: Path
    code: str
    message: str


@dataclass
class LoadResult:
    documents: list[LoadedDocument] = field(default_factory=list)
    issues: list[LoaderIssue] = field(default_factory=list)
    skipped_inactive: list[Path] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


def load_active_documents(documents_dir: Path) -> LoadResult:
    """加载正式目录中的 active 文档，并检测重复编号与版本冲突。"""

    result = LoadResult()
    parsed: list[LoadedDocument] = []

    for path in scan_markdown_files(Path(documents_dir)):
        try:
            document = load_document_file(path)
        except (OSError, ValueError) as exc:
            result.issues.append(
                LoaderIssue(path=path, code="parse_error", message=str(exc))
            )
            continue
        if document.metadata.status != DocumentStatus.ACTIVE:
            result.skipped_inactive.append(path)
            continue
        parsed.append(LoadedDocument(document=document, source_path=path))

    by_id: dict[str, list[LoadedDocument]] = {}
    for item in parsed:
        by_id.setdefault(item.document.metadata.document_id, []).append(item)

    for document_id, items in by_id.items():
        if len(items) == 1:
            result.documents.append(items[0])
            continue
        versions = {item.document.metadata.version for item in items}
        for item in items:
            if len(versions) > 1:
                result.issues.append(
                    LoaderIssue(
                        path=item.source_path,
                        code="version_conflict",
                        message=f"文档 {document_id} 存在多个版本：{', '.join(sorted(versions))}",
                    )
                )
            else:
                result.issues.append(
                    LoaderIssue(
                        path=item.source_path,
                        code="duplicate_id",
                        message=f"文档编号重复：{document_id}",
                    )
                )

    result.documents.sort(key=lambda item: item.document.metadata.document_id)
    result.issues.sort(key=lambda issue: (str(issue.path), issue.code))
    return result
