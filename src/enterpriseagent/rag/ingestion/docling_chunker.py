"""P5.2 Docling HybridChunker 适配、表格上下文保护与可信业务元数据映射。

本模块顶层不导入 ``docling``，仅在真正执行多格式切分时按需导入。Markdown
现有 ``loader.py``/``chunker.py`` 路径保持不变；本模块只处理 P5.1 已保存的
DoclingDocument JSON，不调用 Embedding、Qdrant 或 LLM。
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from enterpriseagent.data_generation.quality import load_document_file
from enterpriseagent.rag.ingestion.docling_parser import (
    PROJECT_ROOT,
    DoclingDependencyError,
    SourceMetadata,
    load_docling_document,
)
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy, SourceProvenance
from enterpriseagent.schemas.document import (
    DocumentId,
    DocumentMetadata,
    DocumentVersion,
)

DEFAULT_TOKENIZER_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_MAX_TOKENS = 512
DEFAULT_METADATA_MANIFEST = (
    PROJECT_ROOT / "data" / "document_samples" / "metadata_manifest.json"
)
TOKENIZER_APPROXIMATION_NOTE = (
    "DashScope text-embedding-v4 未公开本地 Tokenizer；使用 "
    "BAAI/bge-small-zh-v1.5（BertTokenizerFast 中文 WordPiece）作为本地近似计数，"
    "不能保证与 text-embedding-v4 实际 Token 完全一致；"
    "Embedding 输入仍需遵守现有 8000 UTF-8 字节硬限制。"
)
_CONTEXT_CUE_TEXTS = ("如下", "下表")
_CONTEXT_CUE_SUFFIXES = ("：", ":")


class DoclingChunkingError(RuntimeError):
    """Docling 切分、预算或来源处理失败。"""


class DocumentMetadataError(DoclingChunkingError):
    """可信业务元数据缺失、冲突或非法。"""


class TokenizerConfigurationError(DoclingChunkingError):
    """Tokenizer 加载或配置失败。"""


class MetadataSourceRef(BaseModel):
    """可信业务元数据来源引用。"""

    model_config = ConfigDict(extra="forbid")

    type: Literal["markdown_front_matter"]
    path: str = Field(min_length=1)


class MetadataManifestEntry(BaseModel):
    """单个物理来源与业务文档身份的显式映射。"""

    model_config = ConfigDict(extra="forbid")

    source_path: str = Field(min_length=1)
    format: Literal["pdf", "docx", "xlsx"]
    document_id: DocumentId
    version: DocumentVersion
    metadata_source: MetadataSourceRef
    sample_identity: str | None = None


class MetadataManifest(BaseModel):
    """P5.2 本地 Metadata Manifest。"""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["p5.2-metadata-manifest-v1"]
    description: str | None = None
    documents: list[MetadataManifestEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_sources(self) -> MetadataManifest:
        seen: set[str] = set()
        for entry in self.documents:
            normalized = Path(entry.source_path).as_posix()
            if normalized in seen:
                raise ValueError(f"Manifest 中物理来源路径重复：{normalized}")
            seen.add(normalized)
        return self


@dataclass(frozen=True)
class DoclingChunkingConfig:
    """Docling HybridChunker 配置。"""

    max_tokens: int = DEFAULT_MAX_TOKENS
    tokenizer_model: str = DEFAULT_TOKENIZER_MODEL
    tokenizer_artifacts_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise ValueError("max_tokens 必须大于 0")
        if not self.tokenizer_model.strip():
            raise ValueError("tokenizer_model 不能为空")


@dataclass(frozen=True)
class ResolvedBusinessMetadata:
    """经 Manifest 与现有 DocumentMetadata 校验后的业务元数据。"""

    metadata: DocumentMetadata
    metadata_source_type: str
    metadata_source_path: str
    sample_identity: str | None
    source_path: str
    source_format: Literal["pdf", "docx", "xlsx"]
    source_content_hash: str
    source_content_hash_basis: Literal["source_file", "docling_json"]
    source_file_id: str


@dataclass(frozen=True)
class TokenizerInfo:
    """Tokenizer 记录与近似限制说明。"""

    model_name: str
    tokenizer_class: str | None
    library: str = "transformers"
    library_version: str | None = None
    approximation: bool = True
    note: str = TOKENIZER_APPROXIMATION_NOTE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChunkingStats:
    """切分结果 Token 与来源统计。"""

    chunk_count: int
    min_token_count: int
    max_token_count: int
    avg_token_count: float
    raw_min_token_count: int
    raw_max_token_count: int
    raw_avg_token_count: float
    table_chunk_count: int
    context_enhanced_chunk_count: int
    oversized_count: int
    page_count: int | None = None
    sheet_names: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class DoclingChunkingResult:
    """单份 DoclingDocument 的切分结果。"""

    chunks: list[Chunk]
    source: SourceMetadata
    business: ResolvedBusinessMetadata
    tokenizer: TokenizerInfo
    stats: ChunkingStats
    duration_ms: float
    merge_peers: bool
    warnings: list[str] = field(default_factory=list)


@dataclass
class _ProcessedChunk:
    chunk: Any
    doc_items: list[Any]
    context_items: list[Any]
    table_items: list[Any]
    context_enhanced: bool
    contextualized_text: str | None = None
    token_count: int | None = None
    table_context_refs: list[str] = field(default_factory=list)


@dataclass
class _ItemIndex:
    ordered_items: list[Any]
    item_by_ref: dict[str, Any]
    sheet_by_ref: dict[str, tuple[str, int, str]]
    heading_index_by_text: dict[str, int]
    sheet_names: list[str]


def _import_docling_module(name: str) -> Any:
    return importlib.import_module(name)


def _load_chunking_modules() -> SimpleNamespace:
    try:
        chunking = _import_docling_module("docling.chunking")
        hf_tokenizer = _import_docling_module(
            "docling_core.transforms.chunker.tokenizer.huggingface"
        )
        hybrid_chunker = _import_docling_module(
            "docling_core.transforms.chunker.hybrid_chunker"
        )
        serializer_base = _import_docling_module(
            "docling_core.transforms.serializer.base"
        )
        serializer_markdown = _import_docling_module(
            "docling_core.transforms.serializer.markdown"
        )
        doc_types = _import_docling_module("docling_core.types.doc")
    except ImportError as exc:
        raise DoclingDependencyError(
            "未安装 Docling 可选依赖，请执行："
            "uv sync --locked --extra document-processing"
        ) from exc
    return SimpleNamespace(
        HybridChunker=chunking.HybridChunker,
        DocChunk=chunking.DocChunk,
        DocMeta=chunking.DocMeta,
        HuggingFaceTokenizer=hf_tokenizer.HuggingFaceTokenizer,
        ChunkingDocSerializer=hybrid_chunker.ChunkingDocSerializer,
        BaseSerializerProvider=serializer_base.BaseSerializerProvider,
        MarkdownTableSerializer=serializer_markdown.MarkdownTableSerializer,
        GroupItem=doc_types.GroupItem,
        TableItem=doc_types.TableItem,
    )


def _enum_value(value: Any) -> str:
    return str(getattr(value, "value", value))


def _meta_captions(meta: Any) -> list[str]:
    # DocMeta.captions 在当前 docling-core 中标记为 deprecated；直接读取底层字段避免新增警告。
    raw = getattr(meta, "__dict__", {}).get("captions") or []
    return [str(item).strip() for item in raw if str(item).strip()]


def _normalize_relative_path(relative: str, *, label: str) -> str:
    path = Path(relative)
    if path.is_absolute():
        raise DocumentMetadataError(f"{label} 必须是项目内相对路径：{relative}")
    normalized = path.as_posix()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    if not normalized or ".." in Path(normalized).parts:
        raise DocumentMetadataError(f"{label} 非法：{relative}")
    return normalized


def _resolve_project_path(
    root: Path,
    relative: str,
    *,
    label: str,
) -> Path:
    normalized = _normalize_relative_path(relative, label=label)
    root_resolved = root.resolve()
    target = (root_resolved / normalized).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise DocumentMetadataError(f"{label} 不能越出项目根目录：{relative}") from exc
    return target


def load_metadata_manifest(
    manifest_path: Path | str,
    *,
    project_root: Path = PROJECT_ROOT,
) -> MetadataManifest:
    """加载并校验 P5.2 Metadata Manifest。"""

    path = Path(manifest_path)
    if not path.is_absolute():
        path = project_root / path
    if not path.exists():
        raise DocumentMetadataError(f"Metadata Manifest 不存在：{manifest_path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DocumentMetadataError(f"Metadata Manifest 读取失败：{exc}") from exc
    try:
        manifest = MetadataManifest.model_validate(payload)
    except ValidationError as exc:
        raise DocumentMetadataError(f"Metadata Manifest 校验失败：{exc}") from exc
    for entry in manifest.documents:
        _normalize_relative_path(entry.source_path, label="source_path")
        _normalize_relative_path(
            entry.metadata_source.path,
            label="metadata_source.path",
        )
    return manifest


def load_parsed_source_metadata(
    parsed_json_path: Path | str,
    meta_path: Path | str | None = None,
) -> SourceMetadata:
    """读取 P5.1 导出的 ``<stem>.meta.json`` 来源信息。"""

    json_path = Path(parsed_json_path)
    effective_meta = (
        Path(meta_path)
        if meta_path is not None
        else json_path.with_name(f"{json_path.stem}.meta.json")
    )
    if not effective_meta.exists():
        raise DoclingChunkingError(
            f"缺少 P5.1 解析元数据文件：{effective_meta}；"
            "请使用 --meta 显式指定"
        )
    try:
        payload = json.loads(effective_meta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DoclingChunkingError(f"解析元数据读取失败：{exc}") from exc
    source = payload.get("source")
    if not isinstance(source, dict):
        raise DoclingChunkingError("解析元数据缺少 source 对象")
    try:
        return SourceMetadata(
            filename=str(source["filename"]),
            source_path=str(source["source_path"]),
            format=str(source["format"]),
            title=source.get("title"),
            page_count=source.get("page_count"),
            sheet_names=list(source.get("sheet_names") or []),
            pdf_text_layer=source.get("pdf_text_layer"),
            docling_origin=source.get("docling_origin"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise DoclingChunkingError(f"解析元数据 source 字段非法：{exc}") from exc


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_business_metadata(
    manifest: MetadataManifest,
    source: SourceMetadata,
    *,
    parsed_json_path: Path | str | None = None,
    project_root: Path = PROJECT_ROOT,
) -> ResolvedBusinessMetadata:
    """通过 Manifest 复用正式 Markdown Front Matter 的可信业务元数据。"""

    source_path = _normalize_relative_path(source.source_path, label="source.source_path")
    entry = next(
        (
            item
            for item in manifest.documents
            if Path(item.source_path).as_posix() == source_path
        ),
        None,
    )
    if entry is None:
        raise DocumentMetadataError(
            f"物理来源缺少可信业务元数据映射：{source_path}"
        )
    if entry.format != source.format:
        raise DocumentMetadataError(
            f"物理来源格式冲突：manifest={entry.format}，parsed={source.format}"
        )
    metadata_path = _resolve_project_path(
        project_root,
        entry.metadata_source.path,
        label="metadata_source.path",
    )
    if not metadata_path.is_file():
        raise DocumentMetadataError(
            f"可信业务元数据来源不存在：{entry.metadata_source.path}"
        )
    try:
        trusted_document = load_document_file(metadata_path)
    except (OSError, ValueError, TypeError) as exc:
        raise DocumentMetadataError(
            f"可信业务元数据来源校验失败：{entry.metadata_source.path}: {exc}"
        ) from exc
    metadata = trusted_document.metadata
    if metadata.document_id != entry.document_id:
        raise DocumentMetadataError(
            f"Manifest document_id={entry.document_id} 与可信来源 "
            f"{metadata.document_id} 不一致"
        )
    if metadata.version != entry.version:
        raise DocumentMetadataError(
            f"Manifest version={entry.version} 与可信来源 "
            f"{metadata.version} 不一致"
        )

    source_file = _resolve_project_path(
        project_root,
        entry.source_path,
        label="source_path",
    )
    if source_file.is_file():
        content_hash = _sha256_file(source_file)
        hash_basis: Literal["source_file", "docling_json"] = "source_file"
    elif parsed_json_path is not None and Path(parsed_json_path).is_file():
        content_hash = _sha256_file(Path(parsed_json_path))
        hash_basis = "docling_json"
    else:
        raise DocumentMetadataError(
            f"物理源文件不存在且无法计算来源指纹：{entry.source_path}"
        )
    file_id = f"{entry.format}:{entry.source_path}:{content_hash[:16]}"
    return ResolvedBusinessMetadata(
        metadata=metadata,
        metadata_source_type=entry.metadata_source.type,
        metadata_source_path=entry.metadata_source.path,
        sample_identity=entry.sample_identity,
        source_path=entry.source_path,
        source_format=entry.format,
        source_content_hash=content_hash,
        source_content_hash_basis=hash_basis,
        source_file_id=file_id,
    )


def _display_tokenizer_name(model_name: str, project_root: Path) -> str:
    path = Path(model_name)
    if not path.is_absolute():
        return model_name
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.name


def _create_tokenizer(
    config: DoclingChunkingConfig,
    modules: SimpleNamespace,
    project_root: Path,
) -> tuple[Any, TokenizerInfo]:
    try:
        # 优先使用本地缓存，避免已缓存 Tokenizer 仍触发 Hugging Face 网络重试。
        try:
            tokenizer = modules.HuggingFaceTokenizer.from_pretrained(
                model_name=config.tokenizer_model,
                max_tokens=config.max_tokens,
                artifacts_path=config.tokenizer_artifacts_dir,
                local_files_only=True,
            )
        except (OSError, ValueError, RuntimeError):
            tokenizer = modules.HuggingFaceTokenizer.from_pretrained(
                model_name=config.tokenizer_model,
                max_tokens=config.max_tokens,
                artifacts_path=config.tokenizer_artifacts_dir,
            )
    except Exception as exc:
        raise TokenizerConfigurationError(
            f"无法加载 Tokenizer {config.tokenizer_model}：{exc}"
        ) from exc
    raw_tokenizer = tokenizer.get_tokenizer()
    # 计数时允许超过模型最大长度，避免 Transformers 对中间长文本打印无意义警告；
    # 实际 Chunk 预算由 HybridChunker.max_tokens 与最终校验严格控制。
    model_max_length = getattr(raw_tokenizer, "model_max_length", None)
    if isinstance(model_max_length, int) and model_max_length < 1_000_000:
        raw_tokenizer.model_max_length = 1_000_000
    try:
        library_version = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        library_version = None
    info = TokenizerInfo(
        model_name=_display_tokenizer_name(config.tokenizer_model, project_root),
        tokenizer_class=type(raw_tokenizer).__name__,
        library_version=library_version,
    )
    return tokenizer, info


def _build_chunker(
    modules: SimpleNamespace,
    tokenizer: Any,
    *,
    merge_peers: bool,
) -> tuple[Any, Any]:
    class MarkdownTableSerializerProvider(modules.BaseSerializerProvider):
        def get_serializer(self, doc: Any) -> Any:
            return modules.ChunkingDocSerializer(
                doc=doc,
                table_serializer=modules.MarkdownTableSerializer(),
            )

    provider = MarkdownTableSerializerProvider()
    chunker = modules.HybridChunker(
        tokenizer=tokenizer,
        repeat_table_header=True,
        merge_peers=merge_peers,
        serializer_provider=provider,
    )
    return chunker, provider


def _build_item_index(document: Any, modules: SimpleNamespace) -> _ItemIndex:
    ordered_items: list[Any] = []
    item_by_ref: dict[str, Any] = {}
    sheet_by_ref: dict[str, tuple[str, int, str]] = {}
    heading_index_by_text: dict[str, int] = {}
    sheet_names: list[str] = []
    sheet_index_by_ref: dict[str, int] = {}
    group_stack: dict[int, Any] = {}
    heading_index = 0

    for item, level in document.iterate_items(with_groups=True):
        if isinstance(item, modules.GroupItem):
            for key in [key for key in group_stack if key >= level]:
                group_stack.pop(key, None)
            group_stack[level] = item
            if _enum_value(getattr(item, "label", "")) == "sheet":
                sheet_index = len(sheet_names) + 1
                sheet_names.append(str(getattr(item, "name", "") or ""))
                sheet_index_by_ref[str(item.self_ref)] = sheet_index
            continue
        ref = str(getattr(item, "self_ref", ""))
        item_by_ref[ref] = item
        ordered_items.append(item)
        for ancestor_level in sorted(group_stack, reverse=True):
            if ancestor_level >= level:
                continue
            ancestor = group_stack[ancestor_level]
            if _enum_value(getattr(ancestor, "label", "")) == "sheet":
                sheet_by_ref[ref] = (
                    str(getattr(ancestor, "name", "") or ""),
                    sheet_index_by_ref.get(str(ancestor.self_ref), 0),
                    str(ancestor.self_ref),
                )
                break
        label = _enum_value(getattr(item, "label", ""))
        if label in {"title", "section_header"}:
            text = str(getattr(item, "text", "") or "").strip()
            if text:
                heading_index_by_text.setdefault(text, heading_index)
                heading_index += 1
    return _ItemIndex(
        ordered_items=ordered_items,
        item_by_ref=item_by_ref,
        sheet_by_ref=sheet_by_ref,
        heading_index_by_text=heading_index_by_text,
        sheet_names=sheet_names,
    )


def _looks_like_table_context(text: str) -> bool:
    stripped = text.strip()
    if not stripped or len(stripped) > 200:
        return False
    return stripped.endswith(_CONTEXT_CUE_SUFFIXES) or any(
        cue in stripped for cue in _CONTEXT_CUE_TEXTS
    )


def _find_table_context_items(
    table_item: Any,
    index: _ItemIndex,
) -> list[Any]:
    """查找可靠关联的表格 Caption 或紧邻说明（不跨章节、不猜测单位）。"""

    ref = str(getattr(table_item, "self_ref", ""))
    full_table = index.item_by_ref.get(ref, table_item)
    contexts: list[Any] = []
    seen_refs: set[str] = set()
    for caption_ref in getattr(full_table, "captions", []) or []:
        cref = getattr(caption_ref, "cref", None) or getattr(caption_ref, "$ref", None)
        item = index.item_by_ref.get(str(cref))
        if item is not None and str(item.self_ref) not in seen_refs:
            contexts.append(item)
            seen_refs.add(str(item.self_ref))
    try:
        position = index.ordered_items.index(full_table)
    except ValueError:
        position = -1
    if position > 0:
        candidate = index.ordered_items[position - 1]
        label = _enum_value(getattr(candidate, "label", ""))
        if label not in {"title", "section_header", "table"} and label in {
            "text",
            "paragraph",
            "caption",
            "list_item",
        }:
            text = str(getattr(candidate, "text", "") or "")
            ref = str(candidate.self_ref)
            if _looks_like_table_context(text) and ref not in seen_refs:
                contexts.append(candidate)
                seen_refs.add(ref)
    return contexts


def _is_table_item(item: Any, modules: SimpleNamespace) -> bool:
    return (
        isinstance(item, modules.TableItem)
        or _enum_value(getattr(item, "label", "")) == "table"
    )


def _chunk_sheet_info(
    doc_items: list[Any],
    index: _ItemIndex,
    source_format: str,
) -> tuple[str | None, int | None]:
    if source_format != "xlsx":
        return None, None
    for item in doc_items:
        info = index.sheet_by_ref.get(str(item.self_ref))
        if info is not None:
            return info[0], info[1]
    return None, None


def _contextualize(
    chunker: Any,
    chunk: Any,
    *,
    business_title: str,
    sheet_name: str | None,
) -> str:
    """使用 HybridChunker 原生 contextualize，并补充可信文档标题/Sheet 上下文。"""

    base = chunker.contextualize(chunk=chunk)
    prefix_lines: list[str] = []
    title = business_title.strip()
    if title and title not in base:
        prefix_lines.append(title)
    if sheet_name and sheet_name not in base:
        prefix_lines.append(sheet_name)
    if not prefix_lines:
        return base
    return "\n".join([*prefix_lines, base])


def _col_letter(column_index: int) -> str:
    letters = ""
    current = column_index
    while current > 0:
        current, remainder = divmod(current - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters


def _cell_range_from_bbox(bbox: Any) -> str | None:
    try:
        start_col = round(float(bbox.l)) + 1
        end_col = round(float(bbox.r))
        start_row = round(float(bbox.t)) + 1
        end_row = round(float(bbox.b))
    except (TypeError, ValueError, AttributeError):
        return None
    if start_col <= 0 or start_row <= 0 or end_col < start_col or end_row < start_row:
        return None
    start = f"{_col_letter(start_col)}{start_row}"
    end = f"{_col_letter(end_col)}{end_row}"
    return start if start == end else f"{start}:{end}"


def _provenance_for_item(
    item: Any,
    *,
    scope: Literal["doc_item", "table_item", "context_item"],
    source_format: str,
    index: _ItemIndex,
) -> list[SourceProvenance]:
    ref = str(getattr(item, "self_ref", ""))
    label = _enum_value(getattr(item, "label", "")) or None
    if source_format == "docx":
        return [
            SourceProvenance(
                item_ref=ref,
                item_label=label,
                provenance_scope=scope,
            )
        ]
    sheet_info = index.sheet_by_ref.get(ref) if source_format == "xlsx" else None
    sheet_name = sheet_info[0] if sheet_info else None
    sheet_index = sheet_info[1] if sheet_info else None
    provenance_items = list(getattr(item, "prov", []) or [])
    if not provenance_items:
        return [
            SourceProvenance(
                item_ref=ref,
                item_label=label,
                provenance_scope=scope,
                sheet_name=sheet_name,
                sheet_index=sheet_index,
            )
        ]
    result: list[SourceProvenance] = []
    for provenance in provenance_items:
        bbox = getattr(provenance, "bbox", None)
        bbox_payload = (
            [bbox.l, bbox.t, bbox.r, bbox.b] if bbox is not None else None
        )
        coord_origin = (
            _enum_value(getattr(bbox, "coord_origin", ""))
            if bbox is not None
            else None
        )
        charspan = getattr(provenance, "charspan", None)
        if source_format == "pdf":
            result.append(
                SourceProvenance(
                    item_ref=ref,
                    item_label=label,
                    provenance_scope=scope,
                    page_no=getattr(provenance, "page_no", None),
                    bbox=bbox_payload,
                    bbox_unit="pdf_points" if bbox is not None else None,
                    coord_origin=coord_origin or None,
                    charspan=list(charspan) if charspan is not None else None,
                )
            )
        else:
            # XLSX：Docling 的 page_no 是工作表顺序，不能当作 PDF 页码。
            result.append(
                SourceProvenance(
                    item_ref=ref,
                    item_label=label,
                    provenance_scope=scope,
                    page_no=None,
                    bbox=bbox_payload,
                    bbox_unit="cell_index" if bbox is not None else None,
                    coord_origin=coord_origin or None,
                    charspan=list(charspan) if charspan is not None else None,
                    sheet_name=sheet_name,
                    sheet_index=sheet_index,
                    cell_range=_cell_range_from_bbox(bbox) if bbox is not None else None,
                )
            )
    return result


def _chunk_id(
    business: ResolvedBusinessMetadata,
    tokenizer_info: TokenizerInfo,
    max_tokens: int,
    chunk_index: int,
    raw_text: str,
    contextualized_text: str,
    item_refs: list[str],
) -> str:
    payload = "|".join(
        (
            business.metadata.document_id,
            business.metadata.version,
            ChunkStrategy.DOCLING_HYBRID.value,
            business.source_file_id,
            business.source_content_hash,
            tokenizer_info.model_name,
            str(max_tokens),
            str(chunk_index),
            raw_text,
            contextualized_text,
            ",".join(item_refs),
        )
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"chk_{digest}"


def _split_table_to_fit(
    modules: SimpleNamespace,
    chunker: Any,
    provider: Any,
    tokenizer: Any,
    document: Any,
    raw_chunk: Any,
    full_table_item: Any,
    *,
    context_prefix: str,
    business_title: str,
    sheet_name: str | None,
    max_tokens: int,
) -> list[tuple[Any, int]]:
    """使用 HybridChunker 原生 segment() 按完整数据行重新切分超预算表格。"""

    serializer = provider.get_serializer(doc=document)
    table_meta = raw_chunk.meta.model_copy(
        update={"doc_items": [full_table_item]}
    )
    table_chunk = modules.DocChunk(text=raw_chunk.text, meta=table_meta)
    probe = modules.DocChunk(text="", meta=table_meta)
    overhead = tokenizer.count_tokens(
        _contextualize(
            chunker,
            probe,
            business_title=business_title,
            sheet_name=sheet_name,
        )
    )
    context_tokens = (
        tokenizer.count_tokens(context_prefix) if context_prefix else 0
    )
    available = max_tokens - overhead - context_tokens - 2
    if available <= 0:
        raise DoclingChunkingError(
            "表格上下文/标题已占满 Token Budget，无法在不破坏表格结构的前提下切分"
        )
    for _ in range(20):
        segments = chunker.segment(table_chunk, available, serializer)
        if not segments:
            raise DoclingChunkingError("HybridChunker 未能为超预算表格生成片段")
        candidates: list[tuple[Any, int]] = []
        for segment in segments:
            text = (
                f"{context_prefix}\n{segment}"
                if context_prefix
                else segment
            )
            candidate = modules.DocChunk(text=text, meta=table_meta)
            tokens = tokenizer.count_tokens(
                _contextualize(
                    chunker,
                    candidate,
                    business_title=business_title,
                    sheet_name=sheet_name,
                )
            )
            candidates.append((candidate, tokens))
        overflow = max(tokens for _, tokens in candidates) - max_tokens
        if overflow <= 0:
            return candidates
        if available <= overflow:
            break
        available -= overflow
    raise DoclingChunkingError(
        f"表格片段补充标题/上下文后仍超过 Token Budget {max_tokens}，"
        "无法在不破坏单元格/数据行的前提下切分"
    )


def chunk_docling_document(
    document: Any,
    source: SourceMetadata,
    manifest: MetadataManifest,
    *,
    parsed_json_path: Path | str | None = None,
    config: DoclingChunkingConfig | None = None,
    project_root: Path = PROJECT_ROOT,
) -> DoclingChunkingResult:
    """对已加载 DoclingDocument 执行原生 HybridChunker 切分与表格上下文保护。"""

    effective_config = config or DoclingChunkingConfig()
    started = time.perf_counter()
    modules = _load_chunking_modules()
    business = resolve_business_metadata(
        manifest,
        source,
        parsed_json_path=parsed_json_path,
        project_root=project_root,
    )
    tokenizer, tokenizer_info = _create_tokenizer(
        effective_config,
        modules,
        project_root,
    )
    item_index = _build_item_index(document, modules)
    for ref, full_item in item_index.item_by_ref.items():
        if not _is_table_item(full_item, modules):
            continue
        data = getattr(full_item, "data", None)
        for cell in getattr(data, "table_cells", []) or []:
            cell_text = str(getattr(cell, "text", "") or "")
            cell_tokens = tokenizer.count_tokens(cell_text)
            if cell_tokens > effective_config.max_tokens:
                raise DoclingChunkingError(
                    f"表格单元格超过 Token Budget {effective_config.max_tokens}："
                    f"item={ref}, row={getattr(cell, 'start_row_offset_idx', None)}, "
                    f"col={getattr(cell, 'start_col_offset_idx', None)}, "
                    f"tokens={cell_tokens}；无法在预算内完整保留单元格"
                )
    is_sheet_document = bool(item_index.sheet_names)
    merge_peers = not is_sheet_document
    chunker, provider = _build_chunker(
        modules,
        tokenizer,
        merge_peers=merge_peers,
    )

    raw_chunks = list(chunker.chunk(document))
    warnings: list[str] = []
    processed: list[_ProcessedChunk] = []
    for raw_chunk in raw_chunks:
        doc_items = list(raw_chunk.meta.doc_items)
        table_items = [
            item for item in doc_items if _is_table_item(item, modules)
        ]
        doc_refs = {str(item.self_ref) for item in doc_items}
        sheet_name, _ = _chunk_sheet_info(
            doc_items,
            item_index,
            business.source_format,
        )
        business_title = business.metadata.title

        if not table_items:
            processed.append(
                _ProcessedChunk(
                    chunk=raw_chunk,
                    doc_items=doc_items,
                    context_items=[],
                    table_items=[],
                    context_enhanced=False,
                )
            )
            continue

        context_items: list[Any] = []
        associated_context_refs: list[str] = []
        seen_context_refs: set[str] = set()
        for table_item in table_items:
            full_table_item = item_index.item_by_ref.get(
                str(table_item.self_ref),
                table_item,
            )
            for context_item in _find_table_context_items(full_table_item, item_index):
                ref = str(context_item.self_ref)
                if ref not in associated_context_refs:
                    associated_context_refs.append(ref)
                if ref in doc_refs or ref in seen_context_refs:
                    continue
                context_items.append(context_item)
                seen_context_refs.add(ref)
        context_prefix_items = [
            item
            for item in context_items
            if str(getattr(item, "text", "") or "").strip() not in raw_chunk.text
        ]
        context_prefix = "\n".join(
            str(getattr(item, "text", "") or "").strip()
            for item in context_prefix_items
            if str(getattr(item, "text", "") or "").strip()
        )
        candidate_text = (
            f"{context_prefix}\n{raw_chunk.text}"
            if context_prefix
            else raw_chunk.text
        )
        candidate_chunk = modules.DocChunk(
            text=candidate_text,
            meta=raw_chunk.meta,
        )
        candidate_tokens = tokenizer.count_tokens(
            _contextualize(
                chunker,
                candidate_chunk,
                business_title=business_title,
                sheet_name=sheet_name,
            )
        )
        if candidate_tokens <= effective_config.max_tokens:
            processed.append(
                _ProcessedChunk(
                    chunk=candidate_chunk,
                    doc_items=doc_items,
                    context_items=context_items,
                    table_items=table_items,
                    context_enhanced=bool(context_prefix),
                    table_context_refs=associated_context_refs,
                )
            )
            continue
        if len(doc_items) == 1 and _is_table_item(doc_items[0], modules):
            full_table_item = item_index.item_by_ref.get(
                str(doc_items[0].self_ref),
                doc_items[0],
            )
            split_candidates = _split_table_to_fit(
                modules,
                chunker,
                provider,
                tokenizer,
                document,
                raw_chunk,
                full_table_item,
                context_prefix=context_prefix,
                business_title=business_title,
                sheet_name=sheet_name,
                max_tokens=effective_config.max_tokens,
            )
            for candidate, _ in split_candidates:
                processed.append(
                    _ProcessedChunk(
                        chunk=candidate,
                        doc_items=doc_items,
                        context_items=context_items,
                        table_items=table_items,
                        context_enhanced=bool(context_prefix),
                        table_context_refs=associated_context_refs,
                    )
                )
            continue
        if context_prefix:
            warnings.append(
                "table_context_omitted_over_budget:"
                f"{','.join(str(item.self_ref) for item in table_items)}"
            )
        processed.append(
            _ProcessedChunk(
                chunk=raw_chunk,
                doc_items=doc_items,
                context_items=context_items,
                table_items=table_items,
                context_enhanced=False,
                table_context_refs=associated_context_refs,
            )
        )

    final_chunks: list[Chunk] = []
    context_enhanced_count = 0
    table_chunk_count = 0
    for chunk_index, item in enumerate(processed):
        doc_items = item.doc_items
        context_items = item.context_items
        table_items = item.table_items
        sheet_name, sheet_index = _chunk_sheet_info(
            doc_items,
            item_index,
            business.source_format,
        )
        business_title = business.metadata.title
        raw_text = item.chunk.text
        if not raw_text.strip():
            continue
        contextualized = _contextualize(
            chunker,
            item.chunk,
            business_title=business_title,
            sheet_name=sheet_name,
        )
        token_count = tokenizer.count_tokens(contextualized)
        if token_count > effective_config.max_tokens:
            # 标题/Sheet 前缀导致非纯表格 Chunk 超预算时，保留原生 contextualize 并显式报告。
            native_contextualized = chunker.contextualize(chunk=item.chunk)
            native_tokens = tokenizer.count_tokens(native_contextualized)
            if native_tokens <= effective_config.max_tokens:
                warnings.append(
                    f"title_or_sheet_context_omitted_over_budget:chunk_index={chunk_index}"
                )
                contextualized = native_contextualized
                token_count = native_tokens
            else:
                raise DoclingChunkingError(
                    f"Chunk {chunk_index} 的 Contextualized Text 为 {token_count} tokens，"
                    f"超过 Token Budget {effective_config.max_tokens}，拒绝静默输出"
                )

        all_items: list[Any] = list(doc_items)
        seen_item_refs = {str(doc_item.self_ref) for doc_item in all_items}
        for context_item in context_items:
            ref = str(context_item.self_ref)
            if ref not in seen_item_refs:
                all_items.append(context_item)
                seen_item_refs.add(ref)

        provenance: list[SourceProvenance] = []
        source_item_refs: list[str] = []
        for doc_item in doc_items:
            ref = str(doc_item.self_ref)
            if ref not in source_item_refs:
                source_item_refs.append(ref)
            scope: Literal["doc_item", "table_item"] = (
                "table_item"
                if _is_table_item(doc_item, modules)
                else "doc_item"
            )
            provenance.extend(
                _provenance_for_item(
                    doc_item,
                    scope=scope,
                    source_format=business.source_format,
                    index=item_index,
                )
            )
        for context_item in context_items:
            ref = str(context_item.self_ref)
            if ref not in source_item_refs:
                source_item_refs.append(ref)
            provenance.extend(
                _provenance_for_item(
                    context_item,
                    scope="context_item",
                    source_format=business.source_format,
                    index=item_index,
                )
            )
        page_numbers = (
            sorted(
                {
                    entry.page_no
                    for entry in provenance
                    if entry.page_no is not None
                }
            )
            if business.source_format == "pdf"
            else []
        )

        headings = [
            str(value).strip()
            for value in (item.chunk.meta.headings or [])
            if str(value).strip()
        ]
        captions = _meta_captions(item.chunk.meta)
        section: str | None = None
        section_index: int | None = None
        if headings:
            section = headings[-1]
            section_index = item_index.heading_index_by_text.get(section, 0)
        elif sheet_name:
            section = sheet_name
            section_index = max((sheet_index or 1) - 1, 0)

        raw_token_count = tokenizer.count_tokens(raw_text)
        chunk_id = _chunk_id(
            business,
            tokenizer_info,
            effective_config.max_tokens,
            chunk_index,
            raw_text,
            contextualized,
            source_item_refs,
        )
        final_chunks.append(
            Chunk(
                chunk_id=chunk_id,
                document_id=business.metadata.document_id,
                title=business.metadata.title,
                content=raw_text,
                section=section,
                section_index=section_index,
                version=business.metadata.version,
                effective_date=business.metadata.effective_date,
                status=business.metadata.status,
                allowed_roles=list(business.metadata.allowed_roles),
                related_documents=list(business.metadata.related_documents),
                source_path=business.source_path,
                char_start=0,
                char_end=len(raw_text),
                line_start=1,
                line_end=max(1, raw_text.count("\n") + 1),
                chunk_index=chunk_index,
                strategy=ChunkStrategy.DOCLING_HYBRID,
                chunk_size=effective_config.max_tokens,
                chunk_overlap=0,
                is_oversized=False,
                source_format=business.source_format,
                source_file_id=business.source_file_id,
                source_content_hash=business.source_content_hash,
                source_content_hash_basis=business.source_content_hash_basis,
                source_item_refs=source_item_refs,
                provenance=provenance,
                page_numbers=page_numbers,
                headings=headings,
                captions=captions,
                table_context_refs=list(item.table_context_refs),
                contextualized_text=contextualized,
                tokenizer_name=tokenizer_info.model_name,
                tokenizer_class=tokenizer_info.tokenizer_class,
                tokenizer_approximation=tokenizer_info.approximation,
                token_budget=effective_config.max_tokens,
                token_count=token_count,
                raw_token_count=raw_token_count,
                sample_identity=business.sample_identity,
                location_basis="chunk_local",
            )
        )
        if item.context_enhanced:
            context_enhanced_count += 1
        if table_items:
            table_chunk_count += 1

    if not final_chunks:
        raise DoclingChunkingError("未生成任何有效 Chunk")
    token_counts = [chunk.token_count or 0 for chunk in final_chunks]
    raw_token_counts = [chunk.raw_token_count or 0 for chunk in final_chunks]
    duration_ms = (time.perf_counter() - started) * 1000
    stats = ChunkingStats(
        chunk_count=len(final_chunks),
        min_token_count=min(token_counts),
        max_token_count=max(token_counts),
        avg_token_count=round(sum(token_counts) / len(token_counts), 2),
        raw_min_token_count=min(raw_token_counts),
        raw_max_token_count=max(raw_token_counts),
        raw_avg_token_count=round(
            sum(raw_token_counts) / len(raw_token_counts),
            2,
        ),
        table_chunk_count=table_chunk_count,
        context_enhanced_chunk_count=context_enhanced_count,
        oversized_count=sum(
            1
            for chunk in final_chunks
            if (chunk.token_count or 0) > effective_config.max_tokens
        ),
        page_count=source.page_count,
        sheet_names=list(source.sheet_names),
        warnings=list(warnings),
    )
    return DoclingChunkingResult(
        chunks=final_chunks,
        source=source,
        business=business,
        tokenizer=tokenizer_info,
        stats=stats,
        duration_ms=duration_ms,
        merge_peers=merge_peers,
        warnings=warnings,
    )


def chunk_parsed_document(
    parsed_json_path: Path | str,
    manifest_path: Path | str = DEFAULT_METADATA_MANIFEST,
    *,
    meta_path: Path | str | None = None,
    config: DoclingChunkingConfig | None = None,
    project_root: Path = PROJECT_ROOT,
) -> DoclingChunkingResult:
    """从 P5.1 DoclingDocument JSON 直接切分，不重新运行解析模型。"""

    json_path = Path(parsed_json_path)
    if not json_path.exists():
        raise DoclingChunkingError(f"DoclingDocument JSON 不存在：{json_path}")
    source = load_parsed_source_metadata(json_path, meta_path)
    manifest = load_metadata_manifest(manifest_path, project_root=project_root)
    document = load_docling_document(json_path)
    return chunk_docling_document(
        document,
        source,
        manifest,
        parsed_json_path=json_path,
        config=config,
        project_root=project_root,
    )


def write_chunks_jsonl(
    result: DoclingChunkingResult,
    output_path: Path | str,
) -> tuple[Path, Path]:
    """写出独立 Chunk JSONL 与统计 JSON；不触碰正式知识库产物。"""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        for chunk in result.chunks:
            file.write(
                json.dumps(
                    chunk.model_dump(mode="json"),
                    ensure_ascii=False,
                )
                + "\n"
            )
    stats_path = output.with_suffix(".stats.json")
    payload = {
        "source": asdict(result.source),
        "business_metadata": result.business.metadata.model_dump(mode="json"),
        "business_metadata_source": {
            "type": result.business.metadata_source_type,
            "path": result.business.metadata_source_path,
        },
        "physical_source": {
            "source_path": result.business.source_path,
            "source_format": result.business.source_format,
            "source_file_id": result.business.source_file_id,
            "source_content_hash": result.business.source_content_hash,
            "source_content_hash_basis": result.business.source_content_hash_basis,
            "sample_identity": result.business.sample_identity,
        },
        "tokenizer": result.tokenizer.to_dict(),
        "chunking": {
            "strategy": ChunkStrategy.DOCLING_HYBRID.value,
            "max_tokens": result.chunks[0].token_budget if result.chunks else None,
            "merge_peers": result.merge_peers,
            "repeat_table_header": True,
        },
        "stats": asdict(result.stats),
        "duration_ms": round(result.duration_ms, 2),
        "chunks_file": output.name,
    }
    stats_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output, stats_path
