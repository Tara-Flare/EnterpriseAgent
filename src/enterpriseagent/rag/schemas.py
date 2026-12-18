"""Naive RAG 的结构化答案与结果模型。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import Role


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GroundedAnswer(StrictModel):
    """LLM 必须返回的结构化答案。"""

    answer: str = Field(min_length=1)
    answerable: bool
    citations: list[str] = Field(default_factory=list)


class CitationRef(StrictModel):
    """经过上下文标签校验的 Chunk 级引用。"""

    label: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    section: str | None = None
    version: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)


class RetrievalResult(StrictModel):
    """仅检索阶段的结果，不包含答案生成。"""

    status: Literal["success", "insufficient_evidence", "error"]
    query: str = Field(min_length=1)
    role: Role
    strategy: ChunkStrategy
    chunks: list[Chunk] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    retrieval_details: dict[str, object] | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)
    token_usage_available: dict[str, bool] = Field(default_factory=dict)
    latencies_ms: dict[str, float] = Field(default_factory=dict)
    error: str | None = None


class RAGResult(StrictModel):
    """Naive RAG 单轮问答结果。"""

    status: Literal["success", "insufficient_evidence", "error"]
    question: str = Field(min_length=1)
    role: Role
    strategy: ChunkStrategy
    answer: str = ""
    retrieved: list[Chunk] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    citations: list[CitationRef] = Field(default_factory=list)
    token_usage: dict[str, int] = Field(default_factory=dict)
    latencies_ms: dict[str, float] = Field(default_factory=dict)
    retrieval_details: dict[str, object] | None = None
    error: str | None = None
