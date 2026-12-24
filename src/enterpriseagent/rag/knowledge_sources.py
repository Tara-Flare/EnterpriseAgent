"""知识来源配置与 Chunk Strategy 解析。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from enterpriseagent.schemas.chunk import ChunkStrategy

KNOWLEDGE_SOURCE_MARKDOWN = "markdown"
KNOWLEDGE_SOURCE_DOCLING = "docling"
KNOWLEDGE_SOURCE_MARKDOWN_DOCLING = "markdown+docling"
VALID_KNOWLEDGE_SOURCES: tuple[str, ...] = (
    KNOWLEDGE_SOURCE_MARKDOWN,
    KNOWLEDGE_SOURCE_DOCLING,
    KNOWLEDGE_SOURCE_MARKDOWN_DOCLING,
)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
GENERATED_SAMPLES_ROOT = PROJECT_ROOT / "data" / "document_samples" / "generated"
DEFAULT_DOCLING_CHUNK_FILES: tuple[Path, ...] = (
    GENERATED_SAMPLES_ROOT / "chunks" / "pdf_text" / "FIN-001_travel_policy.jsonl",
    GENERATED_SAMPLES_ROOT / "chunks" / "xlsx" / "FIN-001_travel_standards.jsonl",
)
VERIFY_DOCLING_CHUNK_FILES: tuple[Path, ...] = (
    GENERATED_SAMPLES_ROOT / "chunks" / "pdf_text" / "FIN-001_travel_policy.jsonl",
    GENERATED_SAMPLES_ROOT / "chunks" / "xlsx" / "FIN-001_travel_standards.jsonl",
    GENERATED_SAMPLES_ROOT / "chunks" / "docx" / "HR-003_leave_policy.jsonl",
    GENERATED_SAMPLES_ROOT / "chunks" / "pdf_text" / "ADM-005_contract_policy.jsonl",
    GENERATED_SAMPLES_ROOT / "chunks" / "docx" / "FIN-002_reimbursement_policy.jsonl",
    GENERATED_SAMPLES_ROOT / "chunks" / "xlsx" / "HR-001_job_level.jsonl",
)
VERIFY_DOCUMENT_IDS: tuple[str, ...] = (
    "FIN-001",
    "FIN-002",
    "HR-001",
    "HR-003",
    "ADM-005",
)


def parse_docling_chunk_files(
    value: str | Sequence[str | Path] | None,
    *,
    default: tuple[Path, ...] = DEFAULT_DOCLING_CHUNK_FILES,
) -> tuple[Path, ...]:
    """解析 DOCLING_CHUNK_FILES 配置；空值保持默认两份文件兼容。"""

    if value is None:
        return default
    if isinstance(value, str):
        items = [
            item.strip()
            for item in value.replace("\n", ",").split(",")
            if item.strip()
        ]
        if not items:
            return default
    else:
        items = [str(item).strip() for item in value if str(item).strip()]
        if not items:
            return default
    paths: list[Path] = []
    for item in items:
        path = Path(item)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        paths.append(path)
    return tuple(paths)


def parse_document_ids(
    value: str | Sequence[str] | None,
) -> tuple[str, ...]:
    """解析检索文档范围配置；空值表示不限制文档。"""

    if value is None:
        return ()
    if isinstance(value, str):
        raw_items = value.replace("\n", ",").split(",")
    else:
        raw_items = [str(item) for item in value]
    items = [item.strip() for item in raw_items if item.strip()]
    return tuple(dict.fromkeys(items))


def parse_source_formats(
    value: str | Sequence[str] | None,
) -> tuple[str, ...]:
    """解析检索来源格式范围；空值表示不限制来源格式。"""

    formats: list[str] = []
    for item in parse_document_ids(value):
        normalized = item.lower()
        if normalized not in {"pdf", "docx", "xlsx"}:
            raise ValueError(
                "RETRIEVAL_SOURCE_FORMATS 仅支持 pdf、docx、xlsx"
            )
        formats.append(normalized)
    return tuple(dict.fromkeys(formats))


def parse_source_file_ids(
    value: str | Sequence[str] | None,
) -> tuple[str, ...]:
    """解析检索来源文件 ID 范围；空值表示不限制来源文件。"""

    return parse_document_ids(value)


def normalize_knowledge_source(value: str) -> str:
    """规范化并校验知识来源配置。"""

    normalized = str(value or "").strip().lower()
    if normalized not in VALID_KNOWLEDGE_SOURCES:
        supported = ", ".join(VALID_KNOWLEDGE_SOURCES)
        raise ValueError(f"KNOWLEDGE_SOURCE 必须是以下值之一：{supported}")
    return normalized


def resolve_knowledge_strategies(value: str) -> tuple[ChunkStrategy, ...]:
    """将知识来源配置解析为参与检索的 Chunk Strategy 列表。"""

    normalized = normalize_knowledge_source(value)
    if normalized == KNOWLEDGE_SOURCE_MARKDOWN:
        return (ChunkStrategy.MARKDOWN_STRUCTURE,)
    if normalized == KNOWLEDGE_SOURCE_DOCLING:
        return (ChunkStrategy.DOCLING_HYBRID,)
    return (
        ChunkStrategy.MARKDOWN_STRUCTURE,
        ChunkStrategy.DOCLING_HYBRID,
    )


def resolve_retrieval_strategies(
    strategy: ChunkStrategy | str | Sequence[ChunkStrategy | str] | None,
    *,
    default_source: str = KNOWLEDGE_SOURCE_MARKDOWN,
) -> tuple[ChunkStrategy, ...]:
    """解析显式 strategy 或默认知识来源，返回有序、去重的 Strategy 元组。"""

    if strategy is None:
        return resolve_knowledge_strategies(default_source)
    if isinstance(strategy, (list, tuple)):
        resolved: list[ChunkStrategy] = []
        for item in strategy:
            for current in resolve_retrieval_strategies(
                item,
                default_source=default_source,
            ):
                if current not in resolved:
                    resolved.append(current)
        if not resolved:
            raise ValueError("strategy 列表不能为空")
        return tuple(resolved)
    if isinstance(strategy, str):
        normalized = strategy.strip().lower()
        if normalized in VALID_KNOWLEDGE_SOURCES:
            return resolve_knowledge_strategies(normalized)
    return (ChunkStrategy(strategy),)
