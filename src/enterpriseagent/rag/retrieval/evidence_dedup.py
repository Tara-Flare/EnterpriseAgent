"""联合检索时的重复证据处理。

仅用于 Markdown + Docling 多来源联合检索：按业务文档/版本、归一化章节与
内容证据重叠度识别同一制度不同物理文件的重复证据，保留更高分候选，同时
保留同一文档不同章节和同一来源内的有效切分片段。
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from enterpriseagent.rag.retrieval.bm25 import tokenize
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy

_SECTION_PREFIX = re.compile(r"^\s*[一二三四五六七八九十百]+[、.．]\s*")
_WHITESPACE = re.compile(r"\s+")
_DEDUP_CONTAINMENT_THRESHOLD = 0.75


def _normalize_section(value: str | None) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).strip()
    text = _SECTION_PREFIX.sub("", text)
    return _WHITESPACE.sub("", text)


def _normalize_content(value: str) -> str:
    text = unicodedata.normalize("NFKC", value or "").casefold()
    text = re.sub(r"[#*|>`_~-]", "", text)
    return _WHITESPACE.sub("", text)


def _tokens(chunk: Chunk) -> set[str]:
    tokens = set(tokenize(chunk.content))
    if tokens:
        return tokens
    return set(tokenize(f"{chunk.title}\n{chunk.section or ''}"))


def _same_physical_source(left: Chunk, right: Chunk) -> bool:
    return (
        left.strategy == right.strategy
        and left.source_file_id == right.source_file_id
        and left.source_path == right.source_path
    )


def is_duplicate_evidence(left: Chunk, right: Chunk) -> bool:
    """判断两个候选是否表示同一制度的重复证据。"""

    if left.chunk_id == right.chunk_id:
        return True
    if (
        left.document_id != right.document_id
        or left.version != right.version
    ):
        return False
    same_physical = _same_physical_source(left, right)
    left_content = _normalize_content(left.content)
    right_content = _normalize_content(right.content)
    if left_content and left_content == right_content:
        return True
    if same_physical:
        return False
    left_section = _normalize_section(left.section)
    right_section = _normalize_section(right.section)
    if not left_section or left_section != right_section:
        return False
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens:
        return False
    containment = len(left_tokens & right_tokens) / min(
        len(left_tokens),
        len(right_tokens),
    )
    return containment >= _DEDUP_CONTAINMENT_THRESHOLD


def deduplicate_evidence_candidates(
    candidates: Sequence[tuple[Chunk, float]],
) -> tuple[list[tuple[Chunk, float]], int]:
    """按分数排序并去除跨物理来源重复证据，返回保留候选与移除数量。"""

    ordered = sorted(
        candidates,
        key=lambda item: (
            -item[1],
            0 if item[0].strategy == ChunkStrategy.DOCLING_HYBRID else 1,
            item[0].chunk_id,
        ),
    )
    kept: list[tuple[Chunk, float]] = []
    removed = 0
    for chunk, score in ordered:
        if any(is_duplicate_evidence(chunk, existing) for existing, _ in kept):
            removed += 1
            continue
        kept.append((chunk, score))
    return kept, removed
