"""LLM 文档正文生成的结构化输出模型。"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class GeneratedSectionContent(BaseModel):
    """单个章节的正文内容，章节标题由程序控制。"""

    model_config = ConfigDict(extra="forbid")

    paragraphs: list[str] = Field(min_length=1)
    bullets: list[str]

    @field_validator("paragraphs", "bullets")
    @classmethod
    def validate_text_items(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("段落和列表项不能为空或仅包含空白字符")
        return value


class GeneratedDocumentBody(BaseModel):
    """LLM 生成的文档正文，章节数量由程序校验。"""

    model_config = ConfigDict(extra="forbid")

    sections: list[GeneratedSectionContent] = Field(min_length=2)
