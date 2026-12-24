"""FastAPI 请求与响应 Schema；客户端响应与内部 AgentResult 隔离。"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer

from enterpriseagent.schemas.chunk import SourceProvenance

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


_API_CITATION_DOCLING_FIELDS: tuple[str, ...] = (
    "source_format",
    "page_numbers",
    "sheet_name",
    "cell_range",
    "provenance",
    "source_file_id",
)


class CitationResponse(StrictApiModel):
    citation_id: str | None = None
    label: str
    chunk_id: str
    document_id: str
    title: str
    section: str | None = None
    version: str
    source_format: Literal["pdf", "docx", "xlsx"] | None = None
    page_numbers: list[int] = Field(default_factory=list)
    sheet_name: str | None = None
    cell_range: str | None = None
    provenance: list[SourceProvenance] = Field(default_factory=list)
    source_file_id: str | None = None

    @model_serializer(mode="wrap")
    def _serialize_citation(self, handler: Any) -> Any:
        data = handler(self)
        if self.source_format is None:
            for field_name in _API_CITATION_DOCLING_FIELDS:
                data.pop(field_name, None)
        return data


class CitationPreviewBlock(StrictApiModel):
    """引用原文预览块；仅包含受控纯文本/Markdown 表格文本。"""

    kind: Literal["heading", "paragraph", "table", "line"]
    text: str
    highlighted: bool = False


class CitationPreviewTable(StrictApiModel):
    """XLSX 工作表局部预览；行列标识与高亮范围均来自服务端定位。"""

    sheet_name: str | None = None
    rows: list[list[str]] = Field(default_factory=list)
    row_labels: list[str] = Field(default_factory=list)
    col_labels: list[str] = Field(default_factory=list)
    highlight_rows: list[int] = Field(default_factory=list)
    highlight_cols: list[int] = Field(default_factory=list)
    truncated: bool = False


class CitationPreviewResponse(StrictApiModel):
    """受保护的引用原文预览响应；不包含服务器路径、凭据或异常堆栈。"""

    citation_id: str
    label: str
    document_id: str
    title: str
    version: str
    section: str | None = None
    source_format: Literal["markdown", "pdf", "docx", "xlsx"]
    preview_type: Literal[
        "markdown_section",
        "pdf_page",
        "docx_section",
        "xlsx_sheet",
    ]
    location: str
    page_no: int | None = None
    page_numbers: list[int] = Field(default_factory=list)
    sheet_name: str | None = None
    cell_range: str | None = None
    highlight_applied: bool = False
    notice: str | None = None
    image_base64: str | None = None
    image_mime: str | None = None
    blocks: list[CitationPreviewBlock] = Field(default_factory=list)
    table: CitationPreviewTable | None = None


class ToolTraceItem(StrictApiModel):
    tool_name: str
    status: str | None = None
    purpose: str | None = None


class EvidenceStatsDiagnostics(StrictApiModel):
    """Agent 证据统计的安全数值白名单（只含计数，不含正文/来源详情）。"""

    retrieved_knowledge_chunks: int | None = Field(default=None, ge=0)
    context_knowledge_chunks: int | None = Field(default=None, ge=0)
    dropped_knowledge_chunks: int | None = Field(default=None, ge=0)
    retrieved_business_evidence: int | None = Field(default=None, ge=0)
    context_business_evidence: int | None = Field(default=None, ge=0)
    dropped_business_evidence: int | None = Field(default=None, ge=0)
    cited_knowledge_chunks: int | None = Field(default=None, ge=0)
    cited_business_sources: int | None = Field(default=None, ge=0)


class EvidenceGainDiagnostics(StrictApiModel):
    """evidence_gain.totals 的安全计数字段白名单（不返回检索内容/新片段/来源）。"""

    knowledge_retrieval_attempts: int | None = Field(default=None, ge=0)
    new_chunks: int | None = Field(default=None, ge=0)
    duplicate_chunks: int | None = Field(default=None, ge=0)
    suppressed_retrieval_count: int | None = Field(default=None, ge=0)
    business_new_facts: int | None = Field(default=None, ge=0)
    business_duplicate_facts: int | None = Field(default=None, ge=0)
    business_failed_queries: int | None = Field(default=None, ge=0)


class AgentDiagnostics(StrictApiModel):
    """面向客户端的 Agent 运行诊断白名单；不含原始推理/工具结果/业务正文。"""

    iterations: int | None = Field(default=None, ge=0)
    router_calls: int | None = Field(default=None, ge=0)
    router_latency_ms: float | None = Field(default=None, ge=0.0)
    termination_reason: str | None = None
    early_termination_triggered: bool | None = None
    repeated_retrieval_count: int | None = Field(default=None, ge=0)
    no_progress_count: int | None = Field(default=None, ge=0)
    requested_tool_call_count: int | None = Field(default=None, ge=0)
    executed_tool_call_count: int | None = Field(default=None, ge=0)
    skipped_tool_call_count: int | None = Field(default=None, ge=0)
    duplicate_tool_call_count: int | None = Field(default=None, ge=0)
    requested_retrieval_count: int | None = Field(default=None, ge=0)
    verifier_calls: int | None = Field(default=None, ge=0)
    verifier_latency_ms: float | None = Field(default=None, ge=0.0)
    contradiction_count: int | None = Field(default=None, ge=0)
    unsupported_claim_count: int | None = Field(default=None, ge=0)
    repair_attempted: bool | None = None
    repair_success: bool | None = None
    evidence_stats: EvidenceStatsDiagnostics | None = None
    evidence_gain: EvidenceGainDiagnostics | None = None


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
    agent_diagnostics: AgentDiagnostics | None = None


class SessionResponse(StrictApiModel):
    session_id: str
    mode: ModeName


class ExecutionStartRequest(StrictApiModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    session_id: str | None = None
    require_confirmation: bool = False

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        return _validate_question(value)


class ExecutionConfirmRequest(StrictApiModel):
    approved: bool


class ExecutionResponse(StrictApiModel):
    execution_id: str
    thread_id: str
    session_id: str | None = None
    execution_status: str
    agent_status: str | None = None
    request_id: str | None = None
    error_summary: str | None = None
    confirmation_required: bool = False
    confirmation_prompt: str | None = None
    answer: str = ""
    citations: list[CitationResponse] = Field(default_factory=list)
    tool_trace: list[ToolTraceItem] = Field(default_factory=list)
    verification_status: str | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)
    token_usage_available: dict[str, bool] = Field(default_factory=dict)
    latencies_ms: dict[str, float] = Field(default_factory=dict)
    tool_call_count: int = Field(default=0, ge=0)
    retrieval_count: int = Field(default=0, ge=0)
    agent_diagnostics: AgentDiagnostics | None = None


class HealthResponse(StrictApiModel):
    status: str = "ok"
    service: str = "enterpriseagent-api"


class ReadinessComponentStatus(StrEnum):
    """只读依赖探针的单组件状态。"""

    READY = "ready"
    UNAVAILABLE = "unavailable"


class ReadinessOverallStatus(StrEnum):
    """整体依赖就绪状态；不包含任何地址、凭证或异常详情。"""

    READY = "ready"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


class ReadinessResponse(StrictApiModel):
    """认证后的最小只读依赖就绪响应；LLM 仅检查配置完整性，不调用模型。"""

    api: Literal["ready"] = "ready"
    mysql: ReadinessComponentStatus
    qdrant: ReadinessComponentStatus
    llm_configuration: ReadinessComponentStatus
    overall: ReadinessOverallStatus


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
