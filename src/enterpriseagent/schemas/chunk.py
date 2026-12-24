"""文档切分片段模型。"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from enterpriseagent.schemas.company import Role
from enterpriseagent.schemas.document import (
    DocumentId,
    DocumentStatus,
    DocumentVersion,
)


class ChunkStrategy(StrEnum):
    FIXED_SIZE = "fixed_size"
    MARKDOWN_STRUCTURE = "markdown_structure"
    DOCLING_HYBRID = "docling_hybrid"


class SourceProvenance(BaseModel):
    """Docling 来源定位；明确区分 PDF 页码、XLSX 工作表与单元格坐标。"""

    model_config = ConfigDict(extra="forbid")

    item_ref: str = Field(min_length=1)
    item_label: str | None = None
    provenance_scope: Literal["doc_item", "table_item", "context_item"] = "doc_item"
    page_no: int | None = Field(default=None, ge=1)
    bbox: list[float] | None = None
    bbox_unit: Literal["pdf_points", "cell_index"] | None = None
    coord_origin: str | None = None
    charspan: list[int] | None = None
    sheet_name: str | None = None
    sheet_index: int | None = Field(default=None, ge=1)
    cell_range: str | None = None

    @model_validator(mode="after")
    def validate_provenance(self) -> SourceProvenance:
        if self.bbox is not None and len(self.bbox) != 4:
            raise ValueError("bbox 必须包含 4 个坐标值")
        if self.charspan is not None and len(self.charspan) != 2:
            raise ValueError("charspan 必须包含 2 个字符偏移")
        return self


# 这些字段仅用于 Docling 多格式 Chunk；旧策略序列化时移除，保持旧 JSONL 字段完全不变。
DOCLING_OPTIONAL_FIELDS: tuple[str, ...] = (
    "source_format",
    "source_file_id",
    "source_content_hash",
    "source_content_hash_basis",
    "source_item_refs",
    "provenance",
    "page_numbers",
    "headings",
    "captions",
    "table_context_refs",
    "contextualized_text",
    "tokenizer_name",
    "tokenizer_class",
    "tokenizer_approximation",
    "token_budget",
    "token_count",
    "raw_token_count",
    "sample_identity",
    "location_basis",
)


class Chunk(BaseModel):
    """带完整文档元数据与原文定位的切分片段。"""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(pattern=r"^chk_[0-9a-f]{16}$")
    document_id: DocumentId
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    section: str | None = None
    section_index: int | None = Field(default=None, ge=0)
    version: DocumentVersion
    effective_date: date
    status: DocumentStatus
    allowed_roles: list[Role] = Field(min_length=1)
    related_documents: list[DocumentId] = Field(default_factory=list)
    source_path: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    strategy: ChunkStrategy
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)
    is_oversized: bool = False

    # Docling 多格式来源与 Token 元数据（旧策略默认不序列化这些字段）。
    source_format: Literal["pdf", "docx", "xlsx"] | None = None
    source_file_id: str | None = None
    source_content_hash: str | None = None
    source_content_hash_basis: Literal["source_file", "docling_json"] | None = None
    source_item_refs: list[str] = Field(default_factory=list)
    provenance: list[SourceProvenance] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)
    headings: list[str] = Field(default_factory=list)
    captions: list[str] = Field(default_factory=list)
    table_context_refs: list[str] = Field(default_factory=list)
    contextualized_text: str | None = None
    tokenizer_name: str | None = None
    tokenizer_class: str | None = None
    tokenizer_approximation: bool | None = None
    token_budget: int | None = Field(default=None, gt=0)
    token_count: int | None = Field(default=None, ge=0)
    raw_token_count: int | None = Field(default=None, ge=0)
    sample_identity: str | None = None
    location_basis: Literal["chunk_local"] | None = None

    @model_serializer(mode="wrap")
    def _serialize_chunk(self, handler: Any) -> Any:
        data = handler(self)
        if self.strategy != ChunkStrategy.DOCLING_HYBRID:
            for field_name in DOCLING_OPTIONAL_FIELDS:
                data.pop(field_name, None)
        return data

    @model_validator(mode="after")
    def validate_location(self) -> Chunk:
        if self.char_end <= self.char_start:
            raise ValueError("char_end 必须大于 char_start")
        if self.line_end < self.line_start:
            raise ValueError("line_end 不能小于 line_start")
        if (self.section is None) != (self.section_index is None):
            raise ValueError("section 与 section_index 必须同时存在或同时为空")
        if self.strategy == ChunkStrategy.DOCLING_HYBRID:
            if self.location_basis != "chunk_local":
                raise ValueError("Docling Chunk 必须标记 location_basis=chunk_local")
            if self.source_format is None:
                raise ValueError("Docling Chunk 必须包含 source_format")
            if not self.source_item_refs:
                raise ValueError("Docling Chunk 必须包含 source_item_refs")
            if self.token_count is None or self.raw_token_count is None:
                raise ValueError("Docling Chunk 必须包含 token_count 与 raw_token_count")
            if self.token_budget is None:
                raise ValueError("Docling Chunk 必须包含 token_budget")
        return self
