"""文档切分片段模型。"""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from enterpriseagent.schemas.company import Role
from enterpriseagent.schemas.document import (
    DocumentId,
    DocumentStatus,
    DocumentVersion,
)


class ChunkStrategy(StrEnum):
    FIXED_SIZE = "fixed_size"
    MARKDOWN_STRUCTURE = "markdown_structure"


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

    @model_validator(mode="after")
    def validate_location(self) -> Chunk:
        if self.char_end <= self.char_start:
            raise ValueError("char_end 必须大于 char_start")
        if self.line_end < self.line_start:
            raise ValueError("line_end 不能小于 line_start")
        if (self.section is None) != (self.section_index is None):
            raise ValueError("section 与 section_index 必须同时存在或同时为空")
        return self
