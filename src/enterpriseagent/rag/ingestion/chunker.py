"""确定性文档切分：fixed-size 与 Markdown 结构感知。"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from enterpriseagent.rag.ingestion.loader import LoadedDocument
from enterpriseagent.rag.ingestion.paths import portable_source_path
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.document import EnterpriseDocument

DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 64


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap 不能为负数")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap 必须小于 chunk_size")


@dataclass(frozen=True)
class Section:
    heading: str
    index: int
    heading_start: int
    body_start: int
    end: int


@dataclass(frozen=True)
class Block:
    text: str
    start: int
    end: int
    is_table: bool = False


def _parse_sections(content: str) -> list[Section]:
    matches = list(re.finditer(r"^##\s+(.+?)\s*$", content, re.MULTILINE))
    sections: list[Section] = []
    for index, match in enumerate(matches):
        body_start = match.end()
        if content[body_start:body_start + 1] == "\n":
            body_start += 1
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        sections.append(
            Section(
                heading=match.group(1).strip(),
                index=index,
                heading_start=match.start(),
                body_start=body_start,
                end=end,
            )
        )
    return sections


def _section_at(sections: list[Section], offset: int) -> Section | None:
    for section in sections:
        if section.heading_start <= offset < section.end:
            return section
    return None


def _trim(content: str, start: int, end: int) -> tuple[str, int, int] | None:
    raw = content[start:end]
    left = len(raw) - len(raw.lstrip())
    right = len(raw.rstrip())
    if right <= left:
        return None
    return raw.strip(), start + left, start + right


def _line_number(content: str, offset: int) -> int:
    return content.count("\n", 0, max(offset, 0)) + 1


def _chunk_id(
    document: EnterpriseDocument,
    strategy: ChunkStrategy,
    config: ChunkingConfig,
    index: int,
    content: str,
) -> str:
    payload = "|".join(
        (
            document.metadata.document_id,
            document.metadata.version,
            strategy.value,
            str(config.chunk_size),
            str(config.chunk_overlap),
            str(index),
            content,
        )
    )
    return f"chk_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def _make_chunk(
    loaded: LoadedDocument,
    strategy: ChunkStrategy,
    config: ChunkingConfig,
    index: int,
    text: str,
    char_start: int,
    char_end: int,
    section: Section | None,
    *,
    is_oversized: bool = False,
) -> Chunk:
    document = loaded.document
    return Chunk(
        chunk_id=_chunk_id(document, strategy, config, index, text),
        document_id=document.metadata.document_id,
        title=document.metadata.title,
        content=text,
        section=section.heading if section else None,
        section_index=section.index if section else None,
        version=document.metadata.version,
        effective_date=document.metadata.effective_date,
        status=document.metadata.status,
        allowed_roles=list(document.metadata.allowed_roles),
        related_documents=list(document.metadata.related_documents),
        source_path=portable_source_path(loaded.source_path),
        char_start=char_start,
        char_end=char_end,
        line_start=_line_number(document.content, char_start),
        line_end=_line_number(document.content, max(char_end - 1, char_start)),
        chunk_index=index,
        strategy=strategy,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        is_oversized=is_oversized or len(text) > config.chunk_size,
    )


def _chunk_fixed(loaded: LoadedDocument, config: ChunkingConfig) -> list[Chunk]:
    content = loaded.document.content
    sections = _parse_sections(content)
    chunks: list[Chunk] = []
    start = 0
    index = 0
    while start < len(content):
        end = min(start + config.chunk_size, len(content))
        trimmed = _trim(content, start, end)
        if trimmed is not None:
            text, actual_start, actual_end = trimmed
            section = _section_at(sections, actual_start)
            chunks.append(
                _make_chunk(
                    loaded,
                    ChunkStrategy.FIXED_SIZE,
                    config,
                    index,
                    text,
                    actual_start,
                    actual_end,
                    section,
                )
            )
            index += 1
        if end >= len(content):
            break
        start = end - config.chunk_overlap
    return chunks


def _read_line(content: str, offset: int, end: int) -> tuple[str, int]:
    newline = content.find("\n", offset, end)
    if newline == -1:
        return content[offset:end], end
    return content[offset:newline], newline + 1


def _parse_blocks(content: str, start: int, end: int) -> list[Block]:
    blocks: list[Block] = []
    offset = start
    while offset < end:
        line, next_offset = _read_line(content, offset, end)
        if not line.strip():
            offset = next_offset
            continue

        is_table = line.lstrip().startswith("|")
        block_start = offset
        block_end = next_offset
        offset = next_offset
        while offset < end:
            line, next_offset = _read_line(content, offset, end)
            if not line.strip():
                break
            if is_table and not line.lstrip().startswith("|"):
                break
            if not is_table and line.lstrip().startswith("|"):
                break
            block_end = next_offset
            offset = next_offset

        trimmed = _trim(content, block_start, block_end)
        if trimmed is not None:
            text, actual_start, actual_end = trimmed
            blocks.append(
                Block(text=text, start=actual_start, end=actual_end, is_table=is_table)
            )
        offset = block_end
    return blocks


def _split_long_text(
    content: str,
    block: Block,
    limit: int,
    overlap: int,
) -> list[Block]:
    if limit <= 0:
        return [block]
    overlap = min(overlap, limit - 1) if limit > 1 else 0
    parts: list[Block] = []
    start = 0
    while start < len(block.text):
        end = min(start + limit, len(block.text))
        raw = block.text[start:end]
        left = len(raw) - len(raw.lstrip())
        right = len(raw.rstrip())
        if right > left:
            parts.append(
                Block(
                    text=raw.strip(),
                    start=block.start + start + left,
                    end=block.start + start + right,
                )
            )
        if end >= len(block.text):
            break
        start = end - overlap
    return parts


def _chunk_markdown(loaded: LoadedDocument, config: ChunkingConfig) -> list[Chunk]:
    document = loaded.document
    content = document.content
    sections = _parse_sections(content)
    if not sections:
        return _chunk_fixed(loaded, config)

    chunks: list[Chunk] = []
    index = 0
    for section in sections:
        header = f"# {document.metadata.title}\n\n## {section.heading}\n\n"
        body_limit = max(config.chunk_size - len(header), 1)
        blocks = _parse_blocks(content, section.body_start, section.end)
        current: list[Block] = []
        current_length = 0

        def flush(header: str = header, section: Section = section) -> None:
            nonlocal index, current, current_length
            if not current:
                return
            body = "\n\n".join(block.text for block in current)
            text = header + body
            chunks.append(
                _make_chunk(
                    loaded,
                    ChunkStrategy.MARKDOWN_STRUCTURE,
                    config,
                    index,
                    text,
                    current[0].start,
                    current[-1].end,
                    section,
                )
            )
            index += 1
            current = []
            current_length = 0

        for block in blocks:
            if block.is_table and len(block.text) > body_limit:
                flush()
                text = header + block.text
                chunks.append(
                    _make_chunk(
                        loaded,
                        ChunkStrategy.MARKDOWN_STRUCTURE,
                        config,
                        index,
                        text,
                        block.start,
                        block.end,
                        section,
                        is_oversized=True,
                    )
                )
                index += 1
                continue

            if not block.is_table and len(block.text) > body_limit:
                flush()
                for part in _split_long_text(
                    content,
                    block,
                    body_limit,
                    config.chunk_overlap,
                ):
                    text = header + part.text
                    chunks.append(
                        _make_chunk(
                            loaded,
                            ChunkStrategy.MARKDOWN_STRUCTURE,
                            config,
                            index,
                            text,
                            part.start,
                            part.end,
                            section,
                        )
                    )
                    index += 1
                continue

            extra = len(block.text) + (2 if current else 0)
            if current and current_length + extra > body_limit:
                flush()
            current.append(block)
            current_length += extra

        flush()
    return chunks


def chunk_document(
    loaded: LoadedDocument,
    strategy: ChunkStrategy,
    config: ChunkingConfig | None = None,
) -> list[Chunk]:
    """对单份文档执行指定策略的切分。"""

    effective_config = config or ChunkingConfig()
    if strategy == ChunkStrategy.FIXED_SIZE:
        return _chunk_fixed(loaded, effective_config)
    if strategy == ChunkStrategy.MARKDOWN_STRUCTURE:
        return _chunk_markdown(loaded, effective_config)
    raise ValueError(f"未知切分策略：{strategy}")


def chunk_documents(
    documents: list[LoadedDocument],
    strategy: ChunkStrategy,
    config: ChunkingConfig | None = None,
) -> list[Chunk]:
    """按文档编号顺序批量切分。"""

    chunks: list[Chunk] = []
    for loaded in sorted(documents, key=lambda item: item.document.metadata.document_id):
        chunks.extend(chunk_document(loaded, strategy, config))
    return chunks


def chunk_stats(chunks: list[Chunk]) -> dict[str, object]:
    """统计数量、长度、重复率与超长片段。"""

    lengths = [len(chunk.content) for chunk in chunks]
    total = len(chunks)
    unique = len({chunk.content for chunk in chunks})
    duplicate_rate = (total - unique) / total if total else 0.0
    return {
        "count": total,
        "min_length": min(lengths) if lengths else 0,
        "max_length": max(lengths) if lengths else 0,
        "avg_length": round(sum(lengths) / total, 2) if total else 0.0,
        "duplicate_rate": round(duplicate_rate, 4),
        "oversized_count": sum(1 for chunk in chunks if chunk.is_oversized),
    }
