"""FastAPI 请求与响应 Schema；客户端响应与内部 AgentResult 隔离。"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_QUESTION_LENGTH = 2000


class ModeName(StrEnum):
    EFFICIENT = "efficient"
    VERIFIED = "verified"
    AGENTIC = "agentic"


class StrictApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _validate_question(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("问题不能为空")
    if len(cleaned) > MAX_QUESTION_LENGTH:
        raise ValueError(f"问题长度不能超过 {MAX_QUESTION_LENGTH} 个字符")
    return cleaned


class ChatRequest(StrictApiModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    mode: ModeName = ModeName.EFFICIENT

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        return _validate_question(value)


class CreateSessionRequest(StrictApiModel):
    mode: ModeName = ModeName.EFFICIENT


class MessageRequest(StrictApiModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        return _validate_question(value)


class CitationResponse(StrictApiModel):
    label: str
    chunk_id: str
    document_id: str
    title: str
    section: str | None = None
    version: str


class ToolTraceItem(StrictApiModel):
    tool_name: str
    status: str | None = None
    purpose: str | None = None


class ChatResponse(StrictApiModel):
    request_id: str
    session_id: str | None = None
    status: str
    answer: str
    citations: list[CitationResponse] = Field(default_factory=list)
    initial_route: str | None = None
    final_path: str | None = None
    tool_trace: list[ToolTraceItem] = Field(default_factory=list)
    verification_status: str | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)
    token_usage_available: dict[str, bool] = Field(default_factory=dict)
    latencies_ms: dict[str, float] = Field(default_factory=dict)
    tool_call_count: int = Field(default=0, ge=0)
    retrieval_count: int = Field(default=0, ge=0)


class SessionResponse(StrictApiModel):
    session_id: str
    mode: ModeName


class HealthResponse(StrictApiModel):
    status: str = "ok"
    service: str = "enterpriseagent-api"


class MeResponse(StrictApiModel):
    employee_id: str
    role: str
    department: str | None = None


class ModeInfo(StrictApiModel):
    name: ModeName
    label: str
    description: str
    adaptive: bool
    knowledge_mode: str | None = None
    enable_evidence_termination: bool = False
    enable_evidence_verifier: bool = False
    enable_planning_optimization: bool = False
    enable_context_resolution: bool = False


class ModesResponse(StrictApiModel):
    default: ModeName = ModeName.EFFICIENT
    modes: list[ModeInfo]
