"""将检索 Chunk 构建为可引用上下文。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from enterpriseagent.schemas.chunk import Chunk


@dataclass(frozen=True)
class ContextBundle:
    text: str
    chunks_by_label: dict[str, Chunk] = field(default_factory=dict)
    char_count: int = 0
    truncated: bool = False

    @property
    def labels(self) -> list[str]:
        return list(self.chunks_by_label)

    @property
    def empty(self) -> bool:
        return not self.chunks_by_label

    @property
    def chunks(self) -> list[Chunk]:
        return list(self.chunks_by_label.values())


def _docling_location(chunk: Chunk) -> str:
    parts: list[str] = []
    if chunk.source_format == "pdf" and chunk.page_numbers:
        parts.append(
            "页码: " + ",".join(str(page) for page in chunk.page_numbers)
        )
    if chunk.source_format == "xlsx":
        sheet_names = list(
            dict.fromkeys(
                provenance.sheet_name
                for provenance in chunk.provenance
                if provenance.sheet_name
            )
        )
        cell_ranges = list(
            dict.fromkeys(
                provenance.cell_range
                for provenance in chunk.provenance
                if provenance.cell_range
            )
        )
        if sheet_names:
            parts.append("工作表: " + ",".join(sheet_names))
        if cell_ranges:
            parts.append("单元格: " + ",".join(cell_ranges))
    if chunk.source_file_id:
        parts.append(f"来源文件ID: {chunk.source_file_id}")
    return " | ".join(parts)


def _render_block(label: str, chunk: Chunk) -> str:
    section = chunk.section or "无章节"
    if chunk.source_format is None:
        return (
            f"[{label}] 《{chunk.title}》 | 文档编号: {chunk.document_id} | "
            f"章节: {section} | 版本: {chunk.version} | "
            f"来源: {chunk.source_path} | 行: {chunk.line_start}-{chunk.line_end}\n"
            f"{chunk.content}"
        )
    location = _docling_location(chunk)
    header = (
        f"[{label}] 《{chunk.title}》 | 文档编号: {chunk.document_id} | "
        f"章节: {section} | 版本: {chunk.version} | "
        f"来源: {chunk.source_path} | 格式: {chunk.source_format}"
    )
    if location:
        header += f" | {location}"
    return f"{header}\n{chunk.content}"


def build_context(
    chunks: Sequence[Chunk],
    *,
    max_chars: int | None = None,
) -> ContextBundle:
    """按顺序构建上下文，按 chunk_id 去重，超预算时整块跳过。

    不对 Chunk 正文做截断，避免破坏制度表格；未进入上下文的 Chunk 不会
    出现在 label 映射中，因此无法被引用。
    """

    budget = max_chars if max_chars is not None and max_chars > 0 else None
    blocks: list[str] = []
    mapping: dict[str, Chunk] = {}
    seen: set[str] = set()
    char_count = 0
    truncated = False

    for chunk in chunks:
        if chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)
        label = f"C{len(mapping) + 1}"
        block = _render_block(label, chunk)
        extra = len(block) + (2 if blocks else 0)
        if budget is not None and char_count + extra > budget:
            truncated = True
            continue
        blocks.append(block)
        mapping[label] = chunk
        char_count += extra

    return ContextBundle(
        text="\n\n".join(blocks),
        chunks_by_label=mapping,
        char_count=char_count,
        truncated=truncated,
    )
