"""企业知识库文档模型。"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from enterpriseagent.schemas.company import DepartmentId, Role

# 文档编号与版本会被拼接进文件名，必须限制为安全字符以杜绝路径穿越。
DOCUMENT_ID_PATTERN = r"^[A-Za-z][A-Za-z0-9]*-\d{3}$"
VERSION_PATTERN = r"^[0-9]+(?:\.[0-9]+)*$"

DocumentId = Annotated[str, Field(pattern=DOCUMENT_ID_PATTERN)]
DocumentVersion = Annotated[str, Field(pattern=VERSION_PATTERN)]


class DocumentCategory(StrEnum):
    """文档类别。"""

    POLICY = "policy"
    MANUAL = "manual"
    FAQ = "faq"
    PROCESS = "process"
    TECHNICAL = "technical"


class DocumentStatus(StrEnum):
    """文档状态。"""

    ACTIVE = "active"
    EXPIRED = "expired"
    DRAFT = "draft"


class DocumentMetadata(BaseModel):
    """文档元数据，最终写入 Markdown Front Matter。"""

    model_config = ConfigDict(extra="forbid")

    document_id: DocumentId
    title: str = Field(min_length=1)
    department: DepartmentId
    category: DocumentCategory
    version: DocumentVersion = "1.0"
    effective_date: date
    status: DocumentStatus = DocumentStatus.ACTIVE
    allowed_roles: list[Role] = Field(min_length=1)
    related_documents: list[DocumentId] = Field(default_factory=list)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("文档标题不能为空或仅包含空白字符")
        return value


class EnterpriseDocument(BaseModel):
    """完整企业文档，包含元数据与正文。"""

    model_config = ConfigDict(extra="forbid")

    metadata: DocumentMetadata
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("文档正文不能为空或仅包含空白字符")
        return value
