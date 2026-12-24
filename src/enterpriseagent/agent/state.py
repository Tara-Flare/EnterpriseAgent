"""LangGraph Agent State。"""

from __future__ import annotations

from typing import Any, TypedDict

from enterpriseagent.rag.schemas import CitationRef, RAGResult
from enterpriseagent.schemas.agent import (
    AgentIntent,
    AgentStatus,
    BusinessEvidenceRef,
    ToolName,
)
from enterpriseagent.schemas.chunk import Chunk
from enterpriseagent.schemas.llm import ChatMessage, ToolCall


class AgentState(TypedDict, total=False):
    question: str
    intent: AgentIntent | None
    tool_name: ToolName | None
    tool_arguments: dict[str, Any]
    tool_result: Any
    rag_result: RAGResult | None
    answer: str
    citations: list[CitationRef]
    status: AgentStatus | None
    error: str | None
    routing_mode: str
    execution_trace: list[dict[str, Any]]
    token_usage: dict[str, int]
    token_usage_available: dict[str, bool]
    evidence_stats: dict[str, int]
    latencies_ms: dict[str, float]


class AgenticState(TypedDict, total=False):
    question: str
    messages: list[ChatMessage]
    pending_tool_calls: list[ToolCall]
    observations: list[dict[str, Any]]
    knowledge_evidence: list[Chunk]
    business_evidence: list[dict[str, Any]]
    iteration_count: int
    tool_call_count: int
    executed_tool_call_count: int
    skipped_tool_call_count: int
    duplicate_tool_call_count: int
    retrieval_count: int
    requested_retrieval_count: int
    seen_tool_calls: list[str]
    enable_evidence_termination: bool
    enable_planning_optimization: bool
    enable_context_resolution: bool
    require_confirmation: bool
    confirmation_status: str | None
    resolved_query: str | None
    inherited_conditions: dict[str, Any]
    updated_conditions: dict[str, Any]
    context_resolution_status: str | None
    context_conditions: dict[str, Any]
    tool_call_purposes: list[dict[str, Any]]
    planning_termination_reason: str | None
    knowledge_retrieval_exhausted: bool
    termination_reason: str | None
    evidence_gain: dict[str, Any]
    repeated_retrieval_count: int
    no_progress_count: int
    early_termination_triggered: bool
    business_fact_keys: list[str]
    business_new_fact_count: int
    business_duplicate_fact_count: int
    business_failed_query_count: int
    scheduled_tool_call_count: int
    scheduled_retrieval_count: int
    last_batch_had_business_tool: bool
    answer: str
    citations: list[CitationRef]
    business_sources: list[BusinessEvidenceRef]
    status: AgentStatus | None
    error: str | None
    execution_trace: list[dict[str, Any]]
    token_usage: dict[str, int]
    token_usage_available: dict[str, bool]
    evidence_stats: dict[str, int]
    latencies_ms: dict[str, float]
