"""证据、引用与业务记录覆盖度评分。"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

from enterpriseagent.evaluation.score_schemas import EvidenceScore

_SECTION_PREFIX = re.compile(r"^\s*[一二三四五六七八九十百]+[、.．]\s*")
_ID_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Z]{2,5}-\d{3,6}|E\d{4}|L\d{4})(?![A-Za-z0-9])"
)


def _normalize_section(value: str) -> str:
    return _SECTION_PREFIX.sub("", value.strip()).strip()


def _match_document(required: dict[str, Any], chunk: dict[str, Any]) -> bool:
    if required.get("source_id") != chunk.get("document_id"):
        return False
    required_version = str(required.get("version") or "")
    chunk_version = str(chunk.get("version") or "")
    if required_version and chunk_version and required_version != chunk_version:
        return False
    required_section = _normalize_section(str(required.get("location") or ""))
    chunk_section = _normalize_section(str(chunk.get("section") or ""))
    if not required_section or not chunk_section:
        return False
    return (
        required_section == chunk_section
        or required_section.endswith(chunk_section)
        or chunk_section.endswith(required_section)
    )


def _iter_chunks(record: dict[str, Any]) -> Iterable[dict[str, Any]]:
    for chunk in record.get("retrieved_chunks") or []:
        if isinstance(chunk, dict):
            yield chunk
    raw = record.get("raw_result") or {}
    if isinstance(raw, dict):
        for chunk in raw.get("retrieved") or []:
            if isinstance(chunk, dict):
                yield chunk
        for chunk in raw.get("knowledge_chunks") or []:
            if isinstance(chunk, dict):
                yield chunk
        rag_result = raw.get("rag_result")
        if isinstance(rag_result, dict):
            for chunk in rag_result.get("retrieved") or []:
                if isinstance(chunk, dict):
                    yield chunk
    for turn in record.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        for chunk in turn.get("retrieved_chunks") or []:
            if isinstance(chunk, dict):
                yield chunk
        turn_raw = turn.get("raw_result") or {}
        if isinstance(turn_raw, dict):
            for chunk in turn_raw.get("retrieved") or []:
                if isinstance(chunk, dict):
                    yield chunk
            for chunk in turn_raw.get("knowledge_chunks") or []:
                if isinstance(chunk, dict):
                    yield chunk


def _chunk_key(chunk: dict[str, Any], fallback: int) -> tuple[str, ...]:
    chunk_id = chunk.get("chunk_id")
    if chunk_id:
        return ("chunk", str(chunk_id))
    return (
        "chunk",
        str(chunk.get("document_id") or ""),
        str(chunk.get("section") or ""),
        str(chunk.get("version") or ""),
        str(chunk.get("line_start") or ""),
        str(fallback),
    )


def _unique_chunks(record: dict[str, Any]) -> list[dict[str, Any]]:
    seen: set[tuple[str, ...]] = set()
    chunks: list[dict[str, Any]] = []
    for index, chunk in enumerate(_iter_chunks(record)):
        key = _chunk_key(chunk, index)
        if key in seen:
            continue
        seen.add(key)
        chunks.append(chunk)
    return chunks


def _ordered_chunks(record: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    top = [
        item for item in record.get("retrieved_chunks") or [] if isinstance(item, dict)
    ]
    if top:
        return top, "retrieved_chunks"
    raw = record.get("raw_result") or {}
    if isinstance(raw, dict):
        retrieved = [
            item for item in raw.get("retrieved") or [] if isinstance(item, dict)
        ]
        if retrieved:
            return retrieved, "raw_result.retrieved"
        knowledge = [
            item for item in raw.get("knowledge_chunks") or [] if isinstance(item, dict)
        ]
        if knowledge:
            return knowledge, "raw_result.knowledge_chunks"
        rag_result = raw.get("rag_result")
        if isinstance(rag_result, dict):
            nested = [
                item
                for item in rag_result.get("retrieved") or []
                if isinstance(item, dict)
            ]
            if nested:
                return nested, "raw_result.rag_result.retrieved"
    return [], "none"


def _iter_business_sources(record: dict[str, Any]) -> Iterable[dict[str, Any]]:
    for source in record.get("business_sources") or []:
        if isinstance(source, dict):
            yield source
    raw = record.get("raw_result") or {}
    if isinstance(raw, dict):
        for source in raw.get("business_sources") or []:
            if isinstance(source, dict):
                yield source
    for turn in record.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        for source in turn.get("business_sources") or []:
            if isinstance(source, dict):
                yield source
        turn_raw = turn.get("raw_result") or {}
        if isinstance(turn_raw, dict):
            for source in turn_raw.get("business_sources") or []:
                if isinstance(source, dict):
                    yield source


def _iter_business_payloads(record: dict[str, Any]) -> Iterable[Any]:
    if record.get("tool_result") is not None:
        yield record.get("tool_result")
    raw = record.get("raw_result") or {}
    if isinstance(raw, dict):
        if raw.get("tool_result") is not None:
            yield raw.get("tool_result")
        for item in raw.get("business_evidence") or []:
            if isinstance(item, dict):
                yield item.get("result")
    for turn in record.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        turn_raw = turn.get("raw_result") or {}
        if isinstance(turn_raw, dict):
            if turn_raw.get("tool_result") is not None:
                yield turn_raw.get("tool_result")
            for item in turn_raw.get("business_evidence") or []:
                if isinstance(item, dict):
                    yield item.get("result")


def _collect_ids(payload: Any) -> set[str]:
    ids: set[str] = set()
    if isinstance(payload, dict):
        for value in payload.values():
            ids.update(_collect_ids(value))
    elif isinstance(payload, list):
        for value in payload:
            ids.update(_collect_ids(value))
    elif isinstance(payload, str):
        ids.update(_ID_PATTERN.findall(payload))
    return ids


def _unique_business_sources(record: dict[str, Any]) -> list[dict[str, Any]]:
    seen: set[tuple[str, ...]] = set()
    sources: list[dict[str, Any]] = []
    for source in _iter_business_sources(record):
        key = (
            str(source.get("label") or ""),
            str(source.get("tool_name") or ""),
            json.dumps(
                source.get("arguments") or {}, ensure_ascii=False, sort_keys=True
            ),
            ",".join(str(item) for item in source.get("source_ids") or []),
            str(source.get("status") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        sources.append(source)
    return sources


def _business_ids(record: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for source in _unique_business_sources(record):
        for value in source.get("source_ids") or []:
            if isinstance(value, str):
                ids.add(value)
        ids.update(_collect_ids(source.get("result")))
    for payload in _iter_business_payloads(record):
        ids.update(_collect_ids(payload))
    return ids


def _business_source_ids(record: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for source in _unique_business_sources(record):
        for value in source.get("source_ids") or []:
            if isinstance(value, str):
                ids.add(value)
    return ids


def _match_required(
    required: dict[str, Any],
    chunks: list[dict[str, Any]],
    business_ids: set[str],
) -> bool:
    source_type = str(required.get("source_type") or "")
    source_id = str(required.get("source_id") or "")
    if source_type == "document":
        return any(_match_document(required, chunk) for chunk in chunks)
    if source_type == "structured_record":
        return source_id in business_ids
    return False


def _actual_is_relevant(
    chunk: dict[str, Any],
    required_docs: list[dict[str, Any]],
) -> bool:
    return any(_match_document(required, chunk) for required in required_docs)


def score_evidence(
    required_evidence: list[dict[str, Any]],
    record: dict[str, Any],
) -> EvidenceScore:
    required = [
        item
        for item in required_evidence
        if isinstance(item, dict) and item.get("source_id")
    ]
    chunks = _unique_chunks(record)
    business_ids = _business_ids(record)
    matched_required = sum(
        1 for item in required if _match_required(item, chunks, business_ids)
    )
    required_docs = [
        item for item in required if str(item.get("source_type")) == "document"
    ]
    structured_required = [
        item for item in required if str(item.get("source_type")) == "structured_record"
    ]

    required_count = len(required)
    retrieved_count = len(chunks) + len(business_ids)
    recall = matched_required / required_count if required_count else None
    hit_rate = (
        matched_required / retrieved_count
        if required_count and retrieved_count
        else None
    )

    ordered, ordered_source = _ordered_chunks(record)
    precision_at_k: float | None = None
    mrr: float | None = None
    retrieval_count = record.get("retrieval_count")
    if (
        required_docs
        and ordered
        and (retrieval_count is None or retrieval_count <= 1)
        and not record.get("turns")
    ):
        relevant_flags = [
            _actual_is_relevant(chunk, required_docs) for chunk in ordered
        ]
        precision_at_k = sum(relevant_flags) / len(relevant_flags)
        for rank, relevant in enumerate(relevant_flags, start=1):
            if relevant:
                mrr = 1.0 / rank
                break
        if mrr is None:
            mrr = 0.0

    citations = [
        item for item in record.get("citations") or [] if isinstance(item, dict)
    ]
    business_source_entries = _unique_business_sources(record)
    business_source_ids = _business_source_ids(record)
    citation_count = len(citations) + len(business_source_entries)
    citation_precision: float | None = None
    citation_coverage: float | None = None
    if required_count:
        citation_relevant = 0
        for citation in citations:
            if any(
                _match_document(item, citation)
                for item in required
                if str(item.get("source_type") or "") == "document"
            ):
                citation_relevant += 1
        for source in business_source_entries:
            source_ids = set(source.get("source_ids") or [])
            if any(
                str(item.get("source_id")) in source_ids
                for item in required
                if str(item.get("source_type") or "") == "structured_record"
            ):
                citation_relevant += 1
        if citation_count:
            citation_precision = citation_relevant / citation_count
        covered: list[bool] = []
        for item in required:
            source_type = str(item.get("source_type") or "")
            if source_type == "document":
                matched = any(_match_document(item, citation) for citation in citations)
            else:
                matched = str(item.get("source_id")) in business_source_ids
            covered.append(matched)
        citation_coverage = sum(covered) / required_count

    notes: list[str] = []
    if any(chunk for chunk in chunks if str(chunk.get("document_id"))):
        top_count = len(record.get("retrieved_chunks") or [])
        nested_count = len(chunks) - top_count
        if nested_count > 0:
            notes.append(
                f"证据包含嵌套 raw_result/轮次中的 {nested_count} 个额外 Chunk，已合并去重。"
            )
    if record.get("turns"):
        notes.append("多轮证据按轮次累计，不计算单一排序的 MRR。")
    if retrieval_count is not None and retrieval_count > 1:
        notes.append("多次检索的证据为累计集合，Precision@K/MRR 留空。")
    if structured_required and not business_ids:
        notes.append("未发现结构化业务证据，结构化记录覆盖可能为 0。")
    if retrieval_count is None and not ordered:
        notes.append("运行记录缺少明确检索次数，排序指标不可用。")

    return EvidenceScore(
        required_count=required_count,
        retrieved_count=retrieved_count,
        matched_required_count=matched_required,
        required_recall=recall,
        hit_rate=hit_rate,
        precision_at_k=precision_at_k,
        mrr=mrr,
        citation_count=citation_count,
        citation_precision=citation_precision,
        citation_coverage=citation_coverage,
        source_method=ordered_source,
        notes=notes,
    )
