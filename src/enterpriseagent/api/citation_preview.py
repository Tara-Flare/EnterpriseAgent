"""受保护的引用原文预览：服务端引用绑定、重新校验与四格式定位。

本模块只读取服务端已登记引用对应的原始文档与解析产物：
- 不接受客户端指定路径、文件或任意读取范围；
- 每次预览由上层重新加载可信用户并校验文档状态/角色/版本/物理来源；
- 不调用 LLM、Embedding 或 Reranker。
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import math
import re
import secrets
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enterpriseagent.api.schemas import (
    CitationPreviewBlock,
    CitationPreviewResponse,
    CitationPreviewTable,
)
from enterpriseagent.config import Settings
from enterpriseagent.data_generation.quality import load_document_file
from enterpriseagent.rag.knowledge_sources import parse_docling_chunk_files
from enterpriseagent.rag.schemas import CitationRef
from enterpriseagent.schemas.chunk import SourceProvenance
from enterpriseagent.schemas.document import DocumentStatus, EnterpriseDocument
from enterpriseagent.tools.business import UserContext

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DOCUMENT_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*-\d{3}$")
_VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)*$")
_ITEM_REF_RE = re.compile(r"^#/(texts|tables)/(\d+)$")
_SECTION_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")
_MAX_BLOCKS = 80
_MAX_BLOCK_CHARS = 20000
_MAX_XLSX_ROWS = 60
_MAX_XLSX_COLS = 20
_MAX_CELL_CHARS = 500
_PDF_TARGET_WIDTH = 1100.0
_PDF_MAX_SCALE = 2.0
_PDF_MIN_SCALE = 0.5


class CitationPreviewError(RuntimeError):
    """引用预览领域错误基类。"""

    def __init__(self, message: str, *, code: str = "citation_preview_error") -> None:
        super().__init__(message)
        self.code = code


class CitationNotFoundError(CitationPreviewError):
    """引用标识不存在或已过期。"""

    def __init__(self, message: str = "引用预览已过期或不存在，请重新提问获取最新引用") -> None:
        super().__init__(message, code="citation_not_found")


class CitationAccessDeniedError(CitationPreviewError):
    """引用不属于当前用户，或当前身份不再具备文档权限。"""

    def __init__(self, message: str = "无权查看该引用来源") -> None:
        super().__init__(message, code="citation_access_denied")


class CitationStaleError(CitationPreviewError):
    """引用版本、文档状态、物理来源或证据已变化/失效。"""

    def __init__(self, message: str = "引用来源版本变化或已失效，请重新提问获取最新引用") -> None:
        super().__init__(message, code="citation_stale")


class CitationPreviewUnavailableError(CitationPreviewError):
    """预览依赖缺失或渲染失败，无法安全展示。"""

    def __init__(self, message: str = "引用预览服务暂时不可用，请稍后重试") -> None:
        super().__init__(message, code="citation_preview_unavailable")


@dataclass
class StoredCitation:
    """服务端保存的已校验引用快照与归属绑定。"""

    citation_id: str
    citation: CitationRef
    owner_employee_id: str
    request_id: str
    session_id: str | None
    answer_hash: str
    created_at: float
    last_accessed_at: float


class CitationPreviewStore:
    """进程内不透明引用登记表；绑定用户、回答与实际证据。"""

    def __init__(
        self,
        *,
        ttl_seconds: float = 3600.0,
        max_entries: int = 2048,
        clock: Callable[[], float] = time.monotonic,
        token_factory: Callable[[], str] | None = None,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds 必须大于 0")
        if max_entries < 1:
            raise ValueError("max_entries 必须大于 0")
        self.ttl_seconds = float(ttl_seconds)
        self.max_entries = int(max_entries)
        self._clock = clock
        self._token_factory = token_factory or (
            lambda: "cit_" + secrets.token_urlsafe(24)
        )
        self._entries: dict[str, StoredCitation] = {}
        self._dedup: dict[str, str] = {}
        self._lock = threading.RLock()

    def _purge_expired_locked(self, now: float) -> None:
        expired = [
            citation_id
            for citation_id, entry in self._entries.items()
            if now - entry.last_accessed_at > self.ttl_seconds
        ]
        for citation_id in expired:
            self._entries.pop(citation_id, None)
        if expired:
            live_tokens = set(self._entries)
            stale_keys = [
                key for key, token in self._dedup.items() if token not in live_tokens
            ]
            for key in stale_keys:
                self._dedup.pop(key, None)

    def _evict_oldest_locked(self) -> None:
        if not self._entries:
            return
        oldest_id = min(
            self._entries,
            key=lambda item: (
                self._entries[item].last_accessed_at,
                self._entries[item].created_at,
            ),
        )
        self._entries.pop(oldest_id, None)
        stale_keys = [
            key for key, token in self._dedup.items() if token == oldest_id
        ]
        for key in stale_keys:
            self._dedup.pop(key, None)

    def register(
        self,
        citations: Sequence[CitationRef],
        *,
        owner_employee_id: str,
        request_id: str,
        session_id: str | None,
        answer: str,
    ) -> list[str]:
        """为一次回答的已校验引用生成/复用不透明标识。"""

        if not citations:
            return []
        answer_hash = hashlib.sha256(answer.encode("utf-8")).hexdigest()[:24]
        now = self._clock()
        tokens: list[str] = []
        with self._lock:
            self._purge_expired_locked(now)
            for citation in citations:
                citation_payload = citation.model_dump(mode="json")
                dedup_payload = json.dumps(
                    {
                        "owner": owner_employee_id,
                        "request_id": request_id,
                        "session_id": session_id,
                        "answer_hash": answer_hash,
                        "citation": citation_payload,
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                    default=str,
                )
                dedup_key = hashlib.sha256(
                    dedup_payload.encode("utf-8")
                ).hexdigest()
                existing_token = self._dedup.get(dedup_key)
                existing = (
                    self._entries.get(existing_token)
                    if existing_token is not None
                    else None
                )
                if existing is not None:
                    existing.last_accessed_at = now
                    tokens.append(existing_token)
                    continue
                token = ""
                for _ in range(5):
                    candidate = self._token_factory()
                    if candidate and candidate not in self._entries:
                        token = candidate
                        break
                if not token:
                    raise CitationPreviewError("无法生成唯一引用标识")
                while len(self._entries) >= self.max_entries:
                    self._evict_oldest_locked()
                self._entries[token] = StoredCitation(
                    citation_id=token,
                    citation=citation,
                    owner_employee_id=owner_employee_id,
                    request_id=request_id,
                    session_id=session_id,
                    answer_hash=answer_hash,
                    created_at=now,
                    last_accessed_at=now,
                )
                self._dedup[dedup_key] = token
                tokens.append(token)
            return tokens

    def resolve(self, citation_id: str, employee_id: str) -> StoredCitation:
        """解析引用标识并校验归属；跨用户拒绝访问。"""

        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            entry = self._entries.get(str(citation_id or ""))
            if entry is None:
                raise CitationNotFoundError()
            if entry.owner_employee_id != employee_id:
                raise CitationAccessDeniedError()
            entry.last_accessed_at = now
            return entry

    def size(self) -> int:
        with self._lock:
            self._purge_expired_locked(self._clock())
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._dedup.clear()


def _stale(message: str) -> CitationStaleError:
    return CitationStaleError(message)


def _safe_relative_file(project_root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        raise _stale("引用来源路径非法")
    if ".." in path.parts:
        raise _stale("引用来源路径非法")
    resolved = (project_root / path).resolve()
    root = project_root.resolve()
    if not resolved.is_relative_to(root):
        raise _stale("引用来源路径非法")
    return resolved


def _safe_source_file(project_root: Path, relative: str) -> Path:
    source_root = (project_root / "data" / "document_samples" / "source").resolve()
    resolved = _safe_relative_file(project_root, relative)
    if not resolved.is_relative_to(source_root):
        raise _stale("引用物理来源路径非法")
    if not resolved.is_file():
        raise _stale("引用物理来源不存在或已失效")
    return resolved


def _validate_identity_fields(citation: CitationRef) -> None:
    if not _DOCUMENT_ID_RE.fullmatch(citation.document_id) or not _VERSION_RE.fullmatch(
        citation.version
    ):
        raise _stale("引用文档标识或版本非法")


def _find_approved_document(
    project_root: Path,
    citation: CitationRef,
    user: UserContext,
) -> tuple[EnterpriseDocument, Path]:
    _validate_identity_fields(citation)
    documents_dir = (project_root / "data" / "documents").resolve()
    exact = sorted(
        documents_dir.glob(f"*/{citation.document_id}_v{citation.version}.md")
    )
    if not exact:
        any_versions = sorted(
            documents_dir.glob(f"*/{citation.document_id}_v*.md")
        )
        if any_versions:
            raise _stale("引用文档版本已变化，请重新提问获取最新引用")
        raise _stale("引用文档不存在或已失效")
    if len(exact) > 1:
        raise _stale("引用文档存在多个匹配来源")
    path = exact[0].resolve()
    if not path.is_relative_to(documents_dir) or not path.is_file():
        raise _stale("引用文档不存在或已失效")
    # 若同一文档编号存在其他 active 版本，视为版本已变化。
    for other in sorted(documents_dir.glob(f"*/{citation.document_id}_v*.md")):
        resolved_other = other.resolve()
        if resolved_other == path or not resolved_other.is_file():
            continue
        try:
            other_doc = load_document_file(resolved_other)
        except Exception as error:  # noqa: BLE001 - 忽略其他异常文件，不泄露内部错误
            logger.debug(
                "citation_preview_skip_other_document category=%s",
                type(error).__name__,
            )
            continue
        if (
            other_doc.metadata.document_id == citation.document_id
            and other_doc.metadata.status == DocumentStatus.ACTIVE
            and other_doc.metadata.version != citation.version
        ):
            raise _stale("引用文档版本已变化，请重新提问获取最新引用")
    try:
        document = load_document_file(path)
    except Exception as error:  # 统一转为引用失效
        raise _stale("引用文档无法读取或已失效") from error
    if (
        document.metadata.document_id != citation.document_id
        or document.metadata.version != citation.version
        or document.metadata.title != citation.title
    ):
        raise _stale("引用文档元数据已变化，请重新提问获取最新引用")
    if document.metadata.status != DocumentStatus.ACTIVE:
        raise _stale("引用文档已失效或不再处于 active 状态")
    if user.role not in document.metadata.allowed_roles:
        raise CitationAccessDeniedError()
    if citation.source_format is None:
        citation_basename = Path(citation.source_path.replace("\\", "/")).name
        if citation_basename != path.name:
            raise _stale("引用物理来源与当前文档不一致")
    return document, path


def _resolve_docling_source(
    project_root: Path,
    citation: CitationRef,
    user: UserContext,
) -> tuple[EnterpriseDocument, Path, str]:
    _validate_identity_fields(citation)
    source_format = citation.source_format
    if source_format not in {"pdf", "docx", "xlsx"}:
        raise _stale("未知的多格式引用来源")
    source_file_id = citation.source_file_id or ""
    parts = source_file_id.split(":")
    if len(parts) != 3 or parts[0] != source_format:
        raise _stale("引用物理来源标识非法")
    relative_source, hash16 = parts[1], parts[2]
    if not relative_source or not re.fullmatch(r"[0-9a-f]{16}", hash16.lower()):
        raise _stale("引用物理来源标识非法")
    manifest_path = (
        project_root / "data" / "document_samples" / "metadata_manifest.json"
    )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as error:  # manifest 缺失/损坏视为来源失效
        raise _stale("多格式文档元数据清单不可用") from error
    entries = manifest.get("documents") if isinstance(manifest, dict) else None
    if not isinstance(entries, list):
        raise _stale("多格式文档元数据清单格式异常")
    entry = next(
        (
            item
            for item in entries
            if isinstance(item, dict)
            and item.get("source_path") == relative_source
            and item.get("format") == source_format
            and item.get("document_id") == citation.document_id
            and str(item.get("version")) == citation.version
        ),
        None,
    )
    if entry is None:
        raise _stale("引用物理来源与当前文档清单不一致")
    source_file = _safe_source_file(project_root, relative_source)
    try:
        actual_hash = hashlib.sha256(source_file.read_bytes()).hexdigest()
    except OSError as error:
        raise _stale("引用物理来源无法读取或已失效") from error
    if actual_hash[:16].lower() != hash16.lower():
        raise _stale("引用物理来源内容已变化，请重新提问获取最新引用")
    if Path(citation.source_path.replace("\\", "/")).name != source_file.name:
        raise _stale("引用物理来源与引用元数据不一致")
    metadata_source = entry.get("metadata_source")
    if not isinstance(metadata_source, dict) or not isinstance(
        metadata_source.get("path"), str
    ):
        raise _stale("引用文档元数据来源缺失")
    document, approved_path = _find_approved_document(project_root, citation, user)
    metadata_path = _safe_relative_file(
        project_root, str(metadata_source["path"])
    )
    if metadata_path != approved_path:
        raise _stale("引用文档元数据来源与当前正式文档不一致")
    return document, source_file, relative_source


def _chunk_paths(
    project_root: Path,
    settings: Settings,
    *,
    source_format: str | None,
) -> list[Path]:
    paths: list[Path] = []
    if source_format is None:
        paths.extend(
            [
                project_root / "data" / "processed" / "chunks_markdown.jsonl",
                project_root / "data" / "processed" / "chunks_fixed.jsonl",
            ]
        )
    else:
        configured = getattr(settings, "docling_chunk_files", "")
        for configured_path in parse_docling_chunk_files(configured):
            paths.append(Path(configured_path))
        chunks_dir = (
            project_root
            / "data"
            / "document_samples"
            / "generated"
            / "chunks"
        )
        if chunks_dir.is_dir():
            paths.extend(sorted(chunks_dir.rglob("*.jsonl")))
    resolved: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        candidate = path.resolve() if path.is_absolute() else path
        if candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        resolved.append(candidate)
    return resolved


def _find_chunk_record(
    project_root: Path,
    settings: Settings,
    citation: CitationRef,
) -> dict[str, Any] | None:
    for path in _chunk_paths(
        project_root,
        settings,
        source_format=citation.source_format,
    ):
        try:
            with path.open("r", encoding="utf-8") as file:
                for line in file:
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if (
                        isinstance(record, dict)
                        and record.get("chunk_id") == citation.chunk_id
                    ):
                        return record
        except OSError:
            continue
    return None


def _normalized_provenance(items: Any) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in items:
        normalized.append(
            SourceProvenance.model_validate(item).model_dump(mode="json")
        )
    return normalized


def _verify_citation_evidence(
    entry: StoredCitation,
    user: UserContext,
    project_root: Path,
    settings: Settings,
) -> None:
    citation = entry.citation
    record = _find_chunk_record(project_root, settings, citation)
    if record is None:
        raise _stale("引用证据已失效，请重新提问获取最新引用")
    if (
        record.get("document_id") != citation.document_id
        or str(record.get("version")) != citation.version
        or record.get("title") != citation.title
        or record.get("section") != citation.section
    ):
        raise _stale("引用证据元数据已变化，请重新提问获取最新引用")
    if record.get("status") != DocumentStatus.ACTIVE.value:
        raise _stale("引用证据文档已失效")
    allowed_roles = record.get("allowed_roles")
    if not isinstance(allowed_roles, list) or user.role.value not in allowed_roles:
        raise CitationAccessDeniedError()
    if citation.source_format is None:
        if (
            record.get("char_start") != citation.char_start
            or record.get("char_end") != citation.char_end
            or record.get("line_start") != citation.line_start
            or record.get("line_end") != citation.line_end
        ):
            raise _stale("引用证据位置已变化，请重新提问获取最新引用")
    else:
        if record.get("source_file_id") != citation.source_file_id:
            raise _stale("引用证据物理来源已变化")
        if record.get("page_numbers") != citation.page_numbers:
            raise _stale("引用证据页码已变化")
        if _normalized_provenance(record.get("provenance")) != _normalized_provenance(
            [item.model_dump(mode="json") for item in citation.provenance]
        ):
            raise _stale("引用证据定位信息已变化")


def _common_fields(entry: StoredCitation) -> dict[str, Any]:
    citation = entry.citation
    return {
        "citation_id": entry.citation_id,
        "label": citation.label,
        "document_id": citation.document_id,
        "title": citation.title,
        "version": citation.version,
        "section": citation.section,
    }


def _escape_markdown_cell(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\n", " ")
        .strip()
    )


def _docling_table_markdown(table_item: dict[str, Any]) -> str:
    data = table_item.get("data")
    if not isinstance(data, dict):
        return ""
    grid = data.get("grid")
    rows: list[list[str]] = []
    if isinstance(grid, list):
        for row in grid[: _MAX_XLSX_ROWS]:
            if not isinstance(row, list):
                continue
            cells = [
                _escape_markdown_cell(
                    str(
                        cell.get("text", "")
                        if isinstance(cell, dict)
                        else cell
                    )
                )
                for cell in row[: _MAX_XLSX_COLS]
            ]
            if cells:
                rows.append(cells)
    if not rows:
        cells = data.get("table_cells")
        if isinstance(cells, list):
            num_rows = int(data.get("num_rows") or 0)
            num_cols = int(data.get("num_cols") or 0)
            if 0 < num_rows <= _MAX_XLSX_ROWS and 0 < num_cols <= _MAX_XLSX_COLS:
                rows = [["" for _ in range(num_cols)] for _ in range(num_rows)]
                for cell in cells:
                    if not isinstance(cell, dict):
                        continue
                    row_idx = cell.get("start_row_offset_idx")
                    col_idx = cell.get("start_col_offset_idx")
                    if (
                        isinstance(row_idx, int)
                        and isinstance(col_idx, int)
                        and 0 <= row_idx < num_rows
                        and 0 <= col_idx < num_cols
                    ):
                        rows[row_idx][col_idx] = _escape_markdown_cell(
                            str(cell.get("text") or "")
                        )
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    normalized_rows = [
        row + [""] * (width - len(row))
        for row in rows
    ]
    header = normalized_rows[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for row in normalized_rows[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _find_parsed_docling_json(
    project_root: Path,
    relative_source: str,
) -> dict[str, Any] | None:
    parsed_dir = (
        project_root / "data" / "document_samples" / "generated" / "parsed"
    )
    if not parsed_dir.is_dir():
        return None
    resolved_dir = parsed_dir.resolve()
    for meta_path in sorted(parsed_dir.glob("*/*.meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as error:  # noqa: BLE001 - 损坏的辅助元数据跳过
            logger.debug(
                "citation_preview_skip_parsed_meta category=%s",
                type(error).__name__,
            )
            continue
        source = meta.get("source") if isinstance(meta, dict) else None
        if not isinstance(source, dict) or source.get("source_path") != relative_source:
            continue
        artifacts = meta.get("artifacts") if isinstance(meta, dict) else None
        json_name = artifacts.get("json") if isinstance(artifacts, dict) else None
        candidate = (
            meta_path.parent / str(json_name)
            if isinstance(json_name, str) and json_name
            else meta_path.with_name(meta_path.name.replace(".meta.json", ".json"))
        ).resolve()
        if not candidate.is_relative_to(resolved_dir) or not candidate.is_file():
            return None
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - 解析产物损坏按不可用处理
            return None
        return payload if isinstance(payload, dict) else None
    return None


def _docx_blocks_from_docling(
    entry: StoredCitation,
    parsed: dict[str, Any],
) -> list[CitationPreviewBlock]:
    texts = parsed.get("texts")
    tables = parsed.get("tables")
    text_map: dict[str, dict[str, Any]] = {}
    table_map: dict[str, dict[str, Any]] = {}
    if isinstance(texts, list):
        for item in texts:
            if isinstance(item, dict) and isinstance(item.get("self_ref"), str):
                text_map[item["self_ref"]] = item
    if isinstance(tables, list):
        for item in tables:
            if isinstance(item, dict) and isinstance(item.get("self_ref"), str):
                table_map[item["self_ref"]] = item
    section_text = (entry.citation.section or "").strip()
    heading_block: CitationPreviewBlock | None = None
    if section_text:
        for item in text_map.values():
            if (
                item.get("label") == "section_header"
                and str(item.get("text") or "").strip() == section_text
            ):
                heading_block = CitationPreviewBlock(
                    kind="heading",
                    text=section_text,
                    highlighted=False,
                )
                break
    blocks: list[CitationPreviewBlock] = []
    if heading_block is not None:
        blocks.append(heading_block)
    seen_refs: set[str] = set()
    for provenance in entry.citation.provenance:
        ref = provenance.item_ref
        if ref in seen_refs:
            continue
        seen_refs.add(ref)
        match = _ITEM_REF_RE.fullmatch(ref)
        if not match:
            continue
        kind, _ = match.groups()
        if kind == "texts":
            item = text_map.get(ref)
            if item is None:
                continue
            text = str(item.get("text") or item.get("orig") or "").strip()
            if not text:
                continue
            label = str(item.get("label") or "text")
            blocks.append(
                CitationPreviewBlock(
                    kind="heading" if label == "section_header" else "paragraph",
                    text=text,
                    highlighted=True,
                )
            )
        else:
            item = table_map.get(ref)
            if item is None:
                continue
            table_text = _docling_table_markdown(item)
            if not table_text:
                continue
            blocks.append(
                CitationPreviewBlock(
                    kind="table",
                    text=table_text,
                    highlighted=True,
                )
            )
    # 同一 section_header 若被引用，确保其高亮。
    if heading_block is not None and any(
        provenance.item_ref in text_map
        and text_map[provenance.item_ref].get("label") == "section_header"
        and str(text_map[provenance.item_ref].get("text") or "").strip() == section_text
        for provenance in entry.citation.provenance
    ):
        blocks[0] = CitationPreviewBlock(
            kind="heading",
            text=section_text,
            highlighted=True,
        )
    return blocks


def _docx_fallback_blocks(
    docx_path: Path,
    citation: CitationRef,
) -> list[CitationPreviewBlock]:
    try:
        import docx  # type: ignore[import-not-found]
    except ImportError as error:
        raise CitationPreviewUnavailableError(
            "DOCX 预览依赖不可用"
        ) from error
    try:
        document = docx.Document(str(docx_path))
    except Exception as error:  # 文档损坏按来源失效
        raise _stale("引用 DOCX 来源无法读取或已损坏") from error
    section_text = (citation.section or "").strip()
    blocks: list[CitationPreviewBlock] = []
    in_section = not section_text
    found_section = not section_text
    for paragraph in document.paragraphs:
        text = (paragraph.text or "").strip()
        if not text:
            continue
        style_name = ""
        try:
            style_name = str(paragraph.style.name or "")
        except Exception:  # noqa: BLE001 - 样式读取失败不影响文本展示
            style_name = ""
        is_heading = style_name.lower().startswith("heading")
        if section_text and text == section_text:
            found_section = True
            in_section = True
            blocks.append(
                CitationPreviewBlock(
                    kind="heading",
                    text=text,
                    highlighted=False,
                )
            )
            continue
        if not in_section:
            continue
        if is_heading and section_text and text != section_text:
            break
        blocks.append(
            CitationPreviewBlock(
                kind="heading" if is_heading else "paragraph",
                text=text,
                highlighted=section_text != text if found_section else True,
            )
        )
        if len(blocks) >= _MAX_BLOCKS:
            break
    for table in document.tables[:2]:
        rows = [
            [
                _escape_markdown_cell(str(cell.text or ""))
                for cell in row.cells[: _MAX_XLSX_COLS]
            ]
            for row in table.rows[: _MAX_XLSX_ROWS]
        ]
        if not rows:
            continue
        width = max(len(row) for row in rows)
        normalized = [row + [""] * (width - len(row)) for row in rows]
        lines = [
            "| " + " | ".join(normalized[0]) + " |",
            "| " + " | ".join(["---"] * width) + " |",
        ]
        lines.extend(
            "| " + " | ".join(row) + " |" for row in normalized[1:]
        )
        blocks.append(
            CitationPreviewBlock(
                kind="table",
                text="\n".join(lines),
                highlighted=True,
            )
        )
    return blocks


def _render_pdf_preview(
    entry: StoredCitation,
    pdf_path: Path,
) -> CitationPreviewResponse:
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]
        from PIL import Image, ImageDraw  # type: ignore[import-not-found]
    except ImportError as error:
        raise CitationPreviewUnavailableError("PDF 预览依赖不可用") from error
    citation = entry.citation
    page_candidates = [
        item.page_no
        for item in citation.provenance
        if isinstance(item.page_no, int) and item.page_no >= 1
    ] + [page for page in citation.page_numbers if isinstance(page, int) and page >= 1]
    if not page_candidates:
        raise _stale("引用缺少可用的 PDF 页码")
    page_no = page_candidates[0]
    try:
        pdf = pdfium.PdfDocument(str(pdf_path))
    except Exception as error:  # 无法打开按来源失效
        raise _stale("引用 PDF 来源无法读取或已损坏") from error
    try:
        total_pages = len(pdf)
        if page_no > total_pages:
            raise _stale("引用 PDF 页码已失效")
        page = pdf[page_no - 1]
        width_pt, height_pt = page.get_size()
        if width_pt <= 0 or height_pt <= 0:
            raise _stale("引用 PDF 页面尺寸非法")
        scale = min(
            _PDF_MAX_SCALE,
            max(_PDF_MIN_SCALE, _PDF_TARGET_WIDTH / float(width_pt)),
        )
        bitmap = page.render(scale=scale)
        image = bitmap.to_pil().convert("RGB")
    except CitationPreviewError:
        raise
    except Exception as error:  # 渲染失败统一安全提示
        raise CitationPreviewUnavailableError("PDF 页面渲染失败") from error
    finally:
        try:
            pdf.close()
        except Exception as error:  # noqa: BLE001 - 关闭失败不影响响应
            logger.debug(
                "citation_preview_pdf_close_failed category=%s",
                type(error).__name__,
            )

    boxes: list[tuple[float, float, float, float]] = []
    image_width, image_height = image.size
    for item in citation.provenance:
        if (
            item.page_no != page_no
            or item.bbox_unit != "pdf_points"
            or item.bbox is None
            or len(item.bbox) != 4
            or item.coord_origin not in {"BOTTOMLEFT", "TOPLEFT"}
        ):
            continue
        left, top, right, bottom = (float(value) for value in item.bbox)
        if not all(math.isfinite(value) for value in (left, top, right, bottom)):
            continue
        x0_pt = min(left, right)
        x1_pt = max(left, right)
        if item.coord_origin == "BOTTOMLEFT":
            y0_pt = height_pt - max(top, bottom)
            y1_pt = height_pt - min(top, bottom)
        else:
            y0_pt = min(top, bottom)
            y1_pt = max(top, bottom)
        if (
            x0_pt < -2
            or y0_pt < -2
            or x1_pt > width_pt + 2
            or y1_pt > height_pt + 2
        ):
            continue
        x0_pt = max(0.0, x0_pt)
        y0_pt = max(0.0, y0_pt)
        x1_pt = min(width_pt, x1_pt)
        y1_pt = min(height_pt, y1_pt)
        if x1_pt <= x0_pt or y1_pt <= y0_pt:
            continue
        sx = image_width / float(width_pt)
        sy = image_height / float(height_pt)
        boxes.append(
            (
                x0_pt * sx,
                y0_pt * sy,
                x1_pt * sx,
                y1_pt * sy,
            )
        )
    highlight_applied = bool(boxes)
    notice: str | None = None
    if highlight_applied:
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for box in boxes:
            draw.rectangle(
                [box[0], box[1], box[2], box[3]],
                fill=(255, 235, 59, 90),
                outline=(230, 81, 0, 255),
                width=3,
            )
        image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    else:
        notice = "未找到可靠 bbox，已退化为页级预览，未标注高亮区域。"
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    image_base64 = base64.b64encode(buffer.getvalue()).decode("ascii")
    return CitationPreviewResponse(
        **_common_fields(entry),
        source_format="pdf",
        preview_type="pdf_page",
        location=f"PDF 第 {page_no} 页 / 共 {total_pages} 页",
        page_no=page_no,
        page_numbers=list(citation.page_numbers),
        highlight_applied=highlight_applied,
        notice=notice,
        image_base64=image_base64,
        image_mime="image/png",
    )


def _xlsx_cell_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        if value.is_integer():
            return str(int(value))
        return str(value)
    text = str(value).replace("\r\n", "\n").replace("\r", "\n").strip()
    if text.startswith("="):
        return "[公式]"
    return text[:_MAX_CELL_CHARS]


def _render_xlsx_preview(
    entry: StoredCitation,
    xlsx_path: Path,
) -> CitationPreviewResponse:
    try:
        import openpyxl  # type: ignore[import-not-found]
        from openpyxl.utils import get_column_letter, range_boundaries  # type: ignore[import-not-found]
    except ImportError as error:
        raise CitationPreviewUnavailableError("XLSX 预览依赖不可用") from error
    citation = entry.citation
    sheet_candidates = [
        item.sheet_name for item in citation.provenance if item.sheet_name
    ]
    sheet_name = citation.sheet_name or (
        sheet_candidates[0] if sheet_candidates else None
    )
    range_candidates = [
        item.cell_range for item in citation.provenance if item.cell_range
    ]
    cell_range = (
        range_candidates[0]
        if range_candidates
        else (citation.cell_range.split(",")[0].strip() if citation.cell_range else None)
    )
    try:
        workbook = openpyxl.load_workbook(
            filename=str(xlsx_path),
            read_only=True,
            data_only=True,
            keep_links=False,
        )
    except Exception as error:  # 文件损坏按来源失效
        raise _stale("引用 XLSX 来源无法读取或已损坏") from error
    try:
        sheet_names = list(getattr(workbook, "sheetnames", []) or [])
        if not sheet_name:
            sheet_name = sheet_names[0] if sheet_names else None
        if not sheet_name or sheet_name not in sheet_names:
            raise _stale("引用工作表已不存在或已变化")
        worksheet = workbook[sheet_name]
        notice: str | None = None
        truncated = False
        min_col = min_row = 1
        max_col = _MAX_XLSX_COLS
        max_row = _MAX_XLSX_ROWS
        if cell_range:
            try:
                raw_min_col, raw_min_row, raw_max_col, raw_max_row = range_boundaries(
                    cell_range
                )
                if (
                    isinstance(raw_min_col, int)
                    and isinstance(raw_min_row, int)
                    and isinstance(raw_max_col, int)
                    and isinstance(raw_max_row, int)
                    and raw_min_col >= 1
                    and raw_min_row >= 1
                    and raw_max_col >= raw_min_col
                    and raw_max_row >= raw_min_row
                ):
                    min_col = raw_min_col
                    min_row = raw_min_row
                    requested_rows = raw_max_row - raw_min_row + 1
                    requested_cols = raw_max_col - raw_min_col + 1
                    if requested_rows > _MAX_XLSX_ROWS or requested_cols > _MAX_XLSX_COLS:
                        truncated = True
                        notice = (
                            f"引用单元格范围较大，已截取前 {_MAX_XLSX_ROWS} 行、"
                            f"{_MAX_XLSX_COLS} 列展示。"
                        )
                    max_row = raw_min_row + min(requested_rows, _MAX_XLSX_ROWS) - 1
                    max_col = raw_min_col + min(requested_cols, _MAX_XLSX_COLS) - 1
                else:
                    raise ValueError("invalid range")
            except (TypeError, ValueError):  # 范围不可靠时退化到工作表前部
                notice = "单元格范围不可靠，已展示工作表前部区域。"
                min_col = min_row = 1
                max_col = _MAX_XLSX_COLS
                max_row = _MAX_XLSX_ROWS
        else:
            notice = "缺少可靠单元格范围，已展示工作表前部区域。"
            min_col = min_row = 1
            max_col = _MAX_XLSX_COLS
            max_row = _MAX_XLSX_ROWS
        rows_raw = list(
            worksheet.iter_rows(
                min_row=min_row,
                max_row=max_row,
                min_col=min_col,
                max_col=max_col,
                values_only=True,
            )
        )
        rows = [
            [_xlsx_cell_text(value) for value in row]
            for row in rows_raw
        ]
        if not rows:
            rows = []
        row_labels = [str(min_row + index) for index in range(len(rows))]
        col_count = max((len(row) for row in rows), default=0)
        col_labels = [
            get_column_letter(min_col + index) for index in range(col_count)
        ]
        if rows:
            rows = [
                row + [""] * (col_count - len(row))
                for row in rows
            ]
        highlight_rows = list(range(len(rows))) if cell_range else []
        highlight_cols = list(range(col_count)) if cell_range else []
        shown_range = (
            f"{get_column_letter(min_col)}{min_row}:"
            f"{get_column_letter(max(min_col + col_count - 1, min_col))}"
            f"{max(min_row + max(len(rows) - 1, 0), min_row)}"
            if rows
            else (cell_range or "")
        )
        return CitationPreviewResponse(
            **_common_fields(entry),
            source_format="xlsx",
            preview_type="xlsx_sheet",
            location=f"工作表 {sheet_name} / 单元格 {cell_range or shown_range}",
            sheet_name=sheet_name,
            cell_range=cell_range or (shown_range or None),
            highlight_applied=bool(rows and cell_range),
            notice=notice,
            table=CitationPreviewTable(
                sheet_name=sheet_name,
                rows=rows,
                row_labels=row_labels,
                col_labels=col_labels,
                highlight_rows=highlight_rows,
                highlight_cols=highlight_cols,
                truncated=truncated,
            ),
        )
    finally:
        try:
            workbook.close()
        except Exception as error:  # noqa: BLE001 - 关闭失败不影响已读取内容
            logger.debug(
                "citation_preview_xlsx_close_failed category=%s",
                type(error).__name__,
            )


def _render_docx_preview(
    entry: StoredCitation,
    docx_path: Path,
    parsed: dict[str, Any] | None,
) -> CitationPreviewResponse:
    citation = entry.citation
    blocks: list[CitationPreviewBlock] = []
    notice: str | None = None
    if parsed is not None:
        blocks = _docx_blocks_from_docling(entry, parsed)
        if not blocks:
            notice = "Docling 定位项不可用，已使用 DOCX 结构回退预览。"
    else:
        notice = "未找到 Docling 解析产物，已使用 DOCX 结构回退预览。"
    if not blocks:
        blocks = _docx_fallback_blocks(docx_path, citation)
    if not blocks:
        raise _stale("引用 DOCX 章节或段落不存在或已失效")
    location_parts: list[str] = []
    if citation.section:
        location_parts.append(f"章节：{citation.section}")
    item_count = len(citation.provenance)
    if item_count:
        location_parts.append(f"引用项：{item_count} 个")
    location = " / ".join(location_parts) if location_parts else "DOCX 段落"
    return CitationPreviewResponse(
        **_common_fields(entry),
        source_format="docx",
        preview_type="docx_section",
        location=location,
        page_numbers=[],
        highlight_applied=any(block.highlighted for block in blocks),
        notice=notice,
        blocks=blocks,
    )


def _markdown_blocks(
    document: EnterpriseDocument,
    citation: CitationRef,
) -> tuple[list[CitationPreviewBlock], bool]:
    lines = document.content.splitlines()
    if not lines:
        raise _stale("引用 Markdown 文档内容为空")
    line_start = citation.line_start
    line_end = citation.line_end
    if (
        line_start < 1
        or line_end < line_start
        or line_end > len(lines)
    ):
        raise _stale("引用 Markdown 行号已失效")
    heading_idx: int | None = None
    section_end = len(lines)
    section_text = (citation.section or "").strip()
    if section_text:
        for index, line in enumerate(lines):
            match = _SECTION_HEADING_RE.match(line.strip())
            if match and match.group(1).strip() == section_text:
                heading_idx = index
                break
        if heading_idx is None:
            raise _stale("引用 Markdown 章节不存在或已变化")
        for index in range(heading_idx + 1, len(lines)):
            if _SECTION_HEADING_RE.match(lines[index].strip()):
                section_end = index
                break
    else:
        context_start = max(0, line_start - 4)
        heading_idx = context_start
    blocks: list[CitationPreviewBlock] = []
    char_total = 0
    if heading_idx is not None and section_text:
        heading_line = lines[heading_idx]
        blocks.append(
            CitationPreviewBlock(
                kind="heading",
                text=heading_line,
                highlighted=line_start <= heading_idx + 1 <= line_end,
            )
        )
        char_total += len(heading_line)
        cursor = heading_idx + 1
    else:
        cursor = heading_idx if heading_idx is not None else 0
    truncated = False
    while cursor < section_end:
        line = lines[cursor]
        if not line.strip():
            cursor += 1
            continue
        start_cursor = cursor
        if line.lstrip().startswith("|"):
            while (
                cursor < section_end
                and lines[cursor].strip()
                and lines[cursor].lstrip().startswith("|")
            ):
                cursor += 1
            block_lines = lines[start_cursor:cursor]
            kind = "table"
        else:
            while (
                cursor < section_end
                and lines[cursor].strip()
                and not lines[cursor].lstrip().startswith("|")
                and not (
                    section_text
                    and _SECTION_HEADING_RE.match(lines[cursor].strip())
                )
            ):
                cursor += 1
            block_lines = lines[start_cursor:cursor]
            kind = "paragraph"
        text = "\n".join(block_lines).strip()
        if not text:
            continue
        highlighted = any(
            line_start <= index + 1 <= line_end
            for index in range(start_cursor, cursor)
        )
        if len(blocks) >= _MAX_BLOCKS or char_total + len(text) > _MAX_BLOCK_CHARS:
            truncated = True
            break
        blocks.append(
            CitationPreviewBlock(
                kind=kind,
                text=text,
                highlighted=highlighted,
            )
        )
        char_total += len(text)
    if not blocks:
        raise _stale("引用 Markdown 章节内容为空或已失效")
    return blocks, truncated


def _render_markdown_preview(
    entry: StoredCitation,
    document: EnterpriseDocument,
) -> CitationPreviewResponse:
    citation = entry.citation
    blocks, truncated = _markdown_blocks(document, citation)
    location_parts = []
    if citation.section:
        location_parts.append(f"章节：{citation.section}")
    location_parts.append(f"行 {citation.line_start}-{citation.line_end}")
    return CitationPreviewResponse(
        **_common_fields(entry),
        source_format="markdown",
        preview_type="markdown_section",
        location=" / ".join(location_parts),
        highlight_applied=any(block.highlighted for block in blocks),
        notice="章节内容较长，已截取前部预览。" if truncated else None,
        blocks=blocks,
    )


def build_citation_preview(
    entry: StoredCitation,
    *,
    user: UserContext,
    settings: Settings,
    project_root: Path = PROJECT_ROOT,
) -> CitationPreviewResponse:
    """重新校验引用归属/文档/证据，并返回对应格式的受控原文预览。"""

    if entry.owner_employee_id != user.employee_id:
        raise CitationAccessDeniedError()
    citation = entry.citation
    if citation.source_format is None:
        document, _ = _find_approved_document(project_root, citation, user)
        _verify_citation_evidence(entry, user, project_root, settings)
        return _render_markdown_preview(entry, document)
    document, source_file, relative_source = _resolve_docling_source(
        project_root,
        citation,
        user,
    )
    _ = document
    _verify_citation_evidence(entry, user, project_root, settings)
    if citation.source_format == "pdf":
        return _render_pdf_preview(entry, source_file)
    if citation.source_format == "xlsx":
        return _render_xlsx_preview(entry, source_file)
    parsed = _find_parsed_docling_json(project_root, relative_source)
    return _render_docx_preview(entry, source_file, parsed)
