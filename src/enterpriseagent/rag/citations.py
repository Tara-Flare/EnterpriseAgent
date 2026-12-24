"""Chunk 级引用标签解析与校验。"""

from __future__ import annotations

from dataclasses import dataclass, field

from enterpriseagent.rag.context import ContextBundle
from enterpriseagent.rag.schemas import CitationRef
from enterpriseagent.schemas.company import Role
from enterpriseagent.schemas.document import DocumentStatus


@dataclass
class CitationResolution:
    citations: list[CitationRef] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)


def resolve_citations(
    labels: list[str],
    context: ContextBundle,
    role: Role,
) -> CitationResolution:
    """只允许引用本次上下文中的标签，并建立 Chunk 级来源映射。"""

    result = CitationResolution()
    seen: set[str] = set()
    for raw in labels:
        if not isinstance(raw, str):
            result.invalid.append(repr(raw))
            continue
        label = raw.strip()
        if not label or label not in context.chunks_by_label:
            result.invalid.append(label or repr(raw))
            continue
        chunk = context.chunks_by_label[label]
        if (
            chunk.status != DocumentStatus.ACTIVE
            or role not in chunk.allowed_roles
        ):
            result.invalid.append(label)
            continue
        if label in seen:
            result.duplicates.append(label)
            continue
        seen.add(label)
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
        result.citations.append(
            CitationRef(
                label=label,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                title=chunk.title,
                section=chunk.section,
                version=chunk.version,
                source_path=chunk.source_path,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                line_start=chunk.line_start,
                line_end=chunk.line_end,
                source_format=chunk.source_format,
                page_numbers=list(chunk.page_numbers),
                sheet_name=sheet_names[0] if sheet_names else None,
                cell_range=", ".join(cell_ranges) if cell_ranges else None,
                provenance=list(chunk.provenance),
                source_file_id=chunk.source_file_id,
            )
        )
    return result
