"""有界 Agentic RAG：动态工具调用、多跳检索与证据判断。"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import ValidationError

from enterpriseagent.agent.nodes import (
    BUSINESS_ARG_MODELS,
    TOOL_SPECS,
    AgentDependencies,
    _execute_business_tool,
    resolve_year_from_question,
)
from enterpriseagent.agent.planning import (
    explicit_list_limit,
    missing_required_facts,
    planning_status_text,
    required_facts,
    should_suppress_unnecessary_call,
    tool_purpose,
)
from enterpriseagent.agent.prompt import (
    AGENTIC_DECIDE_SYSTEM_PROMPT,
    AGENTIC_PLANNING_DECIDE_SYSTEM_PROMPT,
    build_agentic_answer_messages,
    build_fallback_messages,
    build_planning_answer_messages,
)
from enterpriseagent.agent.state import AgenticState
from enterpriseagent.events import (
    EventSink,
    EventType,
    emit_control_terminal,
    emit_error_terminal,
    emit_event,
    emit_started,
)
from enterpriseagent.rag.citations import resolve_citations
from enterpriseagent.rag.context import ContextBundle, build_context
from enterpriseagent.rag.schemas import CitationRef, GroundedAnswer, RetrievalResult
from enterpriseagent.request_control import (
    RequestControl,
    RequestControlError,
    call_with_request_control,
    check_request_control,
)
from enterpriseagent.schemas.agent import (
    AgentIntent,
    AgentResult,
    AgentStatus,
    BusinessEvidenceRef,
    FallbackDecision,
    SearchKnowledgeArgs,
    ToolName,
)
from enterpriseagent.schemas.chunk import Chunk
from enterpriseagent.schemas.company import Role
from enterpriseagent.schemas.llm import ChatMessage, ChatRole, TokenUsage, ToolCall
from enterpriseagent.tools.business import summarize_expense_claims

MAX_DECISIONS = 5
MAX_TOOL_CALLS = 8
MAX_RETRIEVALS = 3
TERMINAL_STATUSES = {
    AgentStatus.PERMISSION_DENIED,
    AgentStatus.NOT_FOUND,
    AgentStatus.ERROR,
    AgentStatus.BUDGET_EXHAUSTED,
    AgentStatus.CLARIFICATION_REQUIRED,
    AgentStatus.UNSUPPORTED,
    AgentStatus.CANCELLED,
    AgentStatus.DEADLINE_EXCEEDED,
}


class AgentExecutionInterrupted(RuntimeError):
    """Agentic Graph 被 LangGraph interrupt 暂停；不产生最终 AgentResult。"""

    def __init__(self, payload: Any = None) -> None:
        super().__init__("Agentic execution interrupted")
        self.payload = payload


@dataclass(frozen=True)
class AgenticRuntimeContext:
    """请求级 Runtime Context；运行时依赖不写入 AgenticState/Checkpoint。"""

    deps: AgentDependencies
    node_hook: Callable[[str, AgenticState], None] | None = None


@dataclass
class AgenticContext:
    text: str
    knowledge_context: ContextBundle
    business_by_label: dict[str, BusinessEvidenceRef] = field(default_factory=dict)
    business_ids: set[str] = field(default_factory=set)
    char_count: int = 0
    truncated: bool = False
    required_evidence_omitted: bool = False
    omitted_required_tools: tuple[str, ...] = ()


@dataclass
class AgenticCitationResolution:
    citations: list[CitationRef] = field(default_factory=list)
    business_sources: list[BusinessEvidenceRef] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)


def _record_llm_usage(
    current: dict[str, int],
    available: dict[str, bool],
    prefix: str,
    usage: TokenUsage,
) -> None:
    """按调用阶段累计 Token；缺失 usage 时不伪造零值。"""

    keys = {
        "prompt": usage.prompt_tokens,
        "completion": usage.completion_tokens,
        "total": usage.total_tokens,
    }
    for suffix, value in keys.items():
        key = f"{prefix}_{suffix}"
        available[key] = available.get(key, True) and usage.usage_available
        if usage.usage_available:
            current[key] = current.get(key, 0) + value


def _record_retrieval_usage(
    current: dict[str, int],
    available: dict[str, bool],
    usage: dict[str, int],
    usage_available: dict[str, bool],
) -> None:
    for key, value in usage.items():
        current[key] = current.get(key, 0) + value
        available[key] = available.get(key, True) and usage_available.get(key, True)
    for key, is_available in usage_available.items():
        available[key] = available.get(key, True) and is_available


def _trace(state: AgenticState, **entry: Any) -> list[dict[str, Any]]:
    return [*state.get("execution_trace", []), entry]


def _call_key(
    call: ToolCall,
    state: AgenticState,
    deps: AgentDependencies,
) -> str:
    """基于解析后的有效参数生成重复调用键。"""

    try:
        tool_name = ToolName(call.name)
    except ValueError:
        normalized: dict[str, Any] = {
            "name": call.name,
            "arguments": call.arguments,
        }
    else:
        arguments = dict(call.arguments)
        if tool_name == ToolName.SEARCH_KNOWLEDGE:
            arguments = {
                "query": (str(arguments.get("query") or "").strip() or state["question"])
            }
        elif tool_name == ToolName.GET_LEAVE_BALANCE:
            requested_year, ambiguous = resolve_year_from_question(
                state["question"],
                deps.current_date,
                deps.default_year,
            )
            if not ambiguous:
                arguments["year"] = requested_year
                if requested_year is None:
                    arguments.pop("year", None)
        if tool_name in {
            ToolName.GET_EXPENSE_CLAIMS,
            ToolName.GET_LEAVE_RECORDS,
        }:
            explicit_limit = explicit_list_limit(state["question"])
            if explicit_limit is not None:
                arguments["limit"] = explicit_limit
        model = BUSINESS_ARG_MODELS.get(tool_name)
        if model is not None:
            try:
                arguments = model.model_validate(arguments).model_dump(
                    mode="json",
                    exclude_none=True,
                )
            except ValidationError:
                pass
        normalized = {"name": tool_name.value, "arguments": arguments}
    return json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


_INLINE_LABEL = re.compile(r"\b([CB][1-9]\d*)\b")
_BUSINESS_ID = re.compile(r"\b(?:E\d{4}|L\d{4}|EXP-\d{4}|APR-\d{4})\b")


def _inline_labels(answer: str) -> list[str]:
    return list(dict.fromkeys(_INLINE_LABEL.findall(answer)))


def _business_ids(answer: str) -> set[str]:
    return set(_BUSINESS_ID.findall(answer))


def _collect_business_ids(value: Any) -> set[str]:
    ids: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {
                "employee_id",
                "manager_id",
                "approver_id",
                "expense_id",
                "approval_id",
                "leave_id",
            }:
                if isinstance(item, str) and _BUSINESS_ID.fullmatch(item):
                    ids.add(item)
            else:
                ids.update(_collect_business_ids(item))
    elif isinstance(value, list):
        for item in value:
            ids.update(_collect_business_ids(item))
    return ids


def _strip_inline_citations(answer: str) -> str:
    cleaned = re.sub(
        r"[（(]\s*引用\s*[:：]?\s*[CB]\d+(?:\s*[、,，]\s*[CB]\d+)*\s*[)）]",
        "",
        answer,
    )
    cleaned = _INLINE_LABEL.sub("", cleaned)
    cleaned = re.sub(r"[\[【（(]\s*[\]】）)]", "", cleaned)
    return cleaned.strip()


def _ensure_inline_citations(answer: str, labels: list[str]) -> str:
    """确保每个已校验引用在答案正文中出现。"""

    if not labels:
        return answer
    missing = [label for label in labels if label not in _inline_labels(answer)]
    if not missing:
        return answer
    suffix = f"（引用：{'、'.join(missing)}）"
    return answer.rstrip() + suffix


def _evidence_stats(
    knowledge: list[Chunk],
    business_evidence: list[dict[str, Any]],
    *,
    context: AgenticContext | None = None,
    citations: list[CitationRef] | None = None,
    business_sources: list[BusinessEvidenceRef] | None = None,
) -> dict[str, int]:
    retrieved_business = sum(
        1
        for evidence in business_evidence
        if evidence.get("status") == AgentStatus.SUCCESS.value
    )
    context_knowledge = (
        len(context.knowledge_context.chunks_by_label) if context is not None else 0
    )
    context_business = (
        len(context.business_by_label) if context is not None else 0
    )
    cited_knowledge = len(citations or [])
    cited_business = len(business_sources or [])
    return {
        "retrieved_knowledge_chunks": len(knowledge),
        "context_knowledge_chunks": context_knowledge,
        "dropped_knowledge_chunks": max(0, len(knowledge) - context_knowledge),
        "retrieved_business_evidence": retrieved_business,
        "context_business_evidence": context_business,
        "dropped_business_evidence": max(0, retrieved_business - context_business),
        "cited_knowledge_chunks": cited_knowledge,
        "cited_business_sources": cited_business,
    }


def _business_source_ids(tool_name: ToolName, result: Any) -> list[str]:
    if tool_name == ToolName.GET_LEAVE_RECORDS and isinstance(result, list):
        ids = {
            str(row.get("leave_id"))
            for row in result
            if isinstance(row, dict) and row.get("leave_id")
        }
        return sorted(ids)
    if tool_name == ToolName.GET_EXPENSE_CLAIMS and isinstance(result, list):
        ids = {
            str(row.get("expense_id"))
            for row in result
            if isinstance(row, dict) and row.get("expense_id")
        }
        return sorted(ids)
    if not isinstance(result, dict):
        return []
    if tool_name in {
        ToolName.GET_EMPLOYEE_PROFILE,
        ToolName.GET_LEAVE_BALANCE,
    }:
        value = result.get("employee_id")
        return [value] if isinstance(value, str) else []
    if tool_name == ToolName.GET_APPROVAL_STATUS:
        return [
            str(result[key])
            for key in ("approval_id", "expense_id", "employee_id")
            if result.get(key)
        ]
    return []


def _business_fact_keys(tool_name: ToolName, result: Any) -> set[str]:
    if result is None:
        return set()
    rows = result if isinstance(result, list) else [result]
    keys: set[str] = set()
    for row in rows:
        canonical = json.dumps(
            row,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        keys.add(f"{tool_name.value}:{canonical}")
    return keys


def _build_evidence_gain(
    trace: list[dict[str, Any]],
    *,
    repeated_retrieval_count: int,
    no_progress_count: int,
    business_new_fact_count: int,
    business_duplicate_fact_count: int,
    business_failed_query_count: int,
    requested_retrieval_count: int,
    retrieval_count: int,
) -> dict[str, Any]:
    knowledge_entries: list[dict[str, Any]] = []
    business_entries: list[dict[str, Any]] = []
    suppressed_entries: list[dict[str, Any]] = []
    for entry in trace:
        if not isinstance(entry, dict):
            continue
        node = entry.get("node")
        tool_name = entry.get("tool_name")
        status = str(entry.get("status") or "")
        if node == "decide" and status in {
            "suppressed_duplicate_retrieval",
            "suppressed_knowledge_exhausted",
        }:
            suppressed_entries.append(
                {
                    "status": status,
                    "query": entry.get("query"),
                    "reason": entry.get("reason"),
                }
            )
        if node != "execute_tools" or not tool_name:
            continue
        if tool_name == ToolName.SEARCH_KNOWLEDGE.value:
            knowledge_entries.append(
                {
                    "requested_query": entry.get("requested_query"),
                    "normalized_query": entry.get("normalized_query")
                    or entry.get("query"),
                    "status": status,
                    "returned_chunk_count": entry.get(
                        "returned_chunk_count",
                        len(entry.get("returned_chunk_ids") or []),
                    ),
                    "new_chunk_count": entry.get(
                        "new_chunk_count",
                        len(entry.get("new_chunk_ids") or []),
                    ),
                    "new_chunks": entry.get("new_chunks") or [],
                    "new_document_sections": entry.get("new_document_sections")
                    or [],
                    "duplicate_evidence_count": entry.get(
                        "duplicate_evidence_count", 0
                    ),
                    "no_progress_count": entry.get("no_progress_count_after"),
                    "requested_retrieval_count": entry.get(
                        "requested_retrieval_count_after"
                    ),
                    "retrieval_count": entry.get("retrieval_count_after"),
                }
            )
        else:
            business_entries.append(
                {
                    "tool_name": tool_name,
                    "status": status,
                    "new_fact_count": entry.get("new_fact_count", 0),
                    "duplicate_fact_count": entry.get("duplicate_fact_count", 0),
                    "failed_query": bool(entry.get("failed_query", False)),
                }
            )
    return {
        "knowledge_retrievals": knowledge_entries,
        "suppressed_retrievals": suppressed_entries,
        "business_queries": business_entries,
        "totals": {
            "knowledge_retrieval_attempts": len(knowledge_entries),
            "new_chunks": sum(item["new_chunk_count"] for item in knowledge_entries),
            "duplicate_chunks": sum(
                item["duplicate_evidence_count"] for item in knowledge_entries
            ),
            "repeated_retrieval_count": repeated_retrieval_count,
            "no_progress_count": no_progress_count,
            "suppressed_retrieval_count": len(suppressed_entries),
            "business_new_facts": business_new_fact_count,
            "business_duplicate_facts": business_duplicate_fact_count,
            "business_failed_queries": business_failed_query_count,
            "requested_retrieval_count": requested_retrieval_count,
            "retrieval_count": retrieval_count,
        },
    }


def _computed_business_notes(computed: Any) -> list[str]:
    """将后端汇总内部字段转换为用户可理解的业务核对说明。"""

    if not isinstance(computed, dict):
        return []
    notes: list[str] = []
    violation_labels = {
        "amount_exceeds_recorded_cap": "存在申报金额超过记录住宿上限的情况",
        "approved_exceeds_recorded_cap": "存在批准金额超过记录住宿上限的情况",
        "approved_exceeds_amount": "存在批准金额超过申报金额的情况",
        "invalid_recorded_cap": "存在住宿上限缺失或格式无效的记录",
        "invalid_trip_nights": "存在住宿晚数缺失或超出合理范围的记录",
    }
    invalid_labels = (
        ("invalid_amount_count", "存在金额缺失或格式无效的记录"),
        ("invalid_approved_count", "存在批准金额缺失或格式无效的记录"),
        ("invalid_cap_count", "存在住宿上限缺失或格式无效的记录"),
        ("invalid_nights_count", "存在住宿晚数缺失或超出合理范围的记录"),
    )
    complete = computed.get("complete")
    violations = computed.get("constraint_violations")
    invalid_total = sum(
        int(computed.get(key) or 0)
        for key, _ in invalid_labels
        if isinstance(computed.get(key), int)
        and not isinstance(computed.get(key), bool)
    )
    if complete is False or invalid_total or violations:
        notes.append(
            "现有报销数据汇总不完整或存在业务约束冲突，不能视为完整、"
            "无冲突的汇总结果，需人工核对原始记录。"
        )
    if isinstance(violations, list) and violations:
        translated = {
            violation_labels.get(str(code), "存在其他业务约束冲突")
            for code in violations
        }
        notes.append("业务核对提示：" + "；".join(sorted(translated)) + "。")
    invalid_notes = {
        label
        for key, label in invalid_labels
        if isinstance(computed.get(key), int)
        and not isinstance(computed.get(key), bool)
        and computed.get(key) > 0
    }
    if invalid_notes:
        notes.append("数据完整性提示：" + "；".join(sorted(invalid_notes)) + "。")
    latest = computed.get("latest_travel")
    if isinstance(latest, dict):
        latest_violations = latest.get("business_constraint_violations")
        if isinstance(latest_violations, list) and latest_violations:
            translated = {
                violation_labels.get(str(code), "存在其他业务约束冲突")
                for code in latest_violations
            }
            notes.append("最近差旅报销业务核对提示：" + "；".join(sorted(translated)) + "。")
    return list(dict.fromkeys(notes))


def build_agentic_context(
    knowledge: list[Chunk],
    business_evidence: list[dict[str, Any]],
    *,
    max_chars: int,
    required_business_tools: set[str] | None = None,
) -> AgenticContext:
    """按证据类型分配字符预算；混合任务优先保护必要业务证据。

    Required Facts 仅能可靠映射到业务工具，暂不能可靠映射到具体知识 Chunk；
    因此本函数在混合任务中为业务证据保留预算并阻断被淘汰的必要业务证据，
    知识 Chunk 顺序淘汰仍是已知局限。
    """

    required_tools = {str(name) for name in (required_business_tools or set())}
    budget = max_chars if max_chars is not None and max_chars > 0 else None
    candidates: list[tuple[int, ToolName, dict[str, Any], Any, str]] = []
    for index, evidence in enumerate(business_evidence, start=1):
        if evidence.get("status") != AgentStatus.SUCCESS.value:
            continue
        tool_name = ToolName(evidence["tool_name"])
        arguments = evidence.get("arguments", {})
        result = evidence.get("result")
        block = (
            f"[B{index}] 业务工具: {tool_name.value} | "
            f"参数: {json.dumps(arguments, ensure_ascii=False, default=str)}\n"
            f"结果: {json.dumps(result, ensure_ascii=False, default=str)}"
        )
        if evidence.get("computed") is not None:
            block += (
                "\n后端确定性计算: "
                + json.dumps(evidence["computed"], ensure_ascii=False, default=str)
            )
            business_notes = _computed_business_notes(evidence["computed"])
            if business_notes:
                block += (
                    "\n业务核对说明（请用用户可理解的业务语言表述，"
                    "不要直接输出内部字段名或原始 JSON）：\n- "
                    + "\n- ".join(business_notes)
                )
        candidates.append((index, tool_name, arguments, result, block))

    if budget is None:
        selected = candidates
        knowledge_budget: int | None = None
    else:
        mixed = bool(candidates) and bool(knowledge)
        selected_indices: set[int] = set()
        required_candidates = [
            item for item in candidates if item[1].value in required_tools
        ]
        optional_candidates = [
            item for item in candidates if item[1].value not in required_tools
        ]
        business_used = 0
        # 必要业务证据优先，可在总预算内占用所需空间。
        for item in required_candidates:
            extra = len(item[4]) + 2
            if business_used + extra <= budget:
                selected_indices.add(item[0])
                business_used += extra
        # 非必要业务证据在混合任务中最多使用保留的业务份额，避免挤占知识预算；
        # 若必要业务证据已占用超过一半预算，仍为必要业务补充证据保留少量空间，
        # 但至少保留 25% 预算给知识证据。
        if mixed:
            optional_cap = max(
                budget // 2,
                budget - max(1, budget // 4),
            )
        else:
            optional_cap = budget
        for item in optional_candidates:
            extra = len(item[4]) + 2
            if (
                business_used + extra > optional_cap
                or business_used + extra > budget
            ):
                continue
            selected_indices.add(item[0])
            business_used += extra
        selected = [item for item in candidates if item[0] in selected_indices]
        knowledge_budget = max(0, budget - business_used)

    if budget is not None and knowledge_budget == 0 and knowledge:
        knowledge_context = ContextBundle(
            text="",
            chunks_by_label={},
            char_count=0,
            truncated=True,
        )
    else:
        knowledge_context = build_context(
            knowledge,
            max_chars=knowledge_budget if budget is not None else max_chars,
        )
    parts = [knowledge_context.text] if knowledge_context.text else []
    char_count = knowledge_context.char_count
    business_by_label: dict[str, BusinessEvidenceRef] = {}
    business_ids: set[str] = set()
    included_indices: set[int] = set()
    included_tool_names: set[str] = set()
    truncated = knowledge_context.truncated
    for index, tool_name, arguments, result, block in selected:
        extra = len(block) + (2 if parts else 0)
        if budget is not None and char_count + extra > budget:
            truncated = True
            continue
        parts.append(block)
        char_count += extra
        included_indices.add(index)
        included_tool_names.add(tool_name.value)
        business_by_label[f"B{index}"] = BusinessEvidenceRef(
            label=f"B{index}",
            tool_name=tool_name,
            arguments=arguments,
            source_ids=_business_source_ids(tool_name, result),
            status=AgentStatus.SUCCESS.value,
        )
        business_ids.update(_collect_business_ids(result))
    if len(included_indices) < len(candidates):
        truncated = True
    retrieved_tool_names = {item[1].value for item in candidates}
    omitted_required = tuple(
        sorted((required_tools & retrieved_tool_names) - included_tool_names)
    )
    return AgenticContext(
        text="\n\n".join(parts),
        knowledge_context=knowledge_context,
        business_by_label=business_by_label,
        business_ids=business_ids,
        char_count=char_count,
        truncated=truncated,
        required_evidence_omitted=bool(omitted_required),
        omitted_required_tools=omitted_required,
    )


def resolve_agentic_citations(
    labels: list[str],
    context: AgenticContext,
    role: Role,
) -> AgenticCitationResolution:
    result = AgenticCitationResolution()
    seen: set[str] = set()
    knowledge_labels: list[str] = []
    for raw in labels:
        if not isinstance(raw, str):
            result.invalid.append(repr(raw))
            continue
        label = raw.strip()
        if not label:
            result.invalid.append(repr(raw))
            continue
        if label in seen:
            result.duplicates.append(label)
            continue
        seen.add(label)
        if label.startswith("C"):
            knowledge_labels.append(label)
        elif label.startswith("B"):
            source = context.business_by_label.get(label)
            if source is None:
                result.invalid.append(label)
            else:
                result.business_sources.append(source)
        else:
            result.invalid.append(label)
    knowledge_resolution = resolve_citations(
        knowledge_labels,
        context.knowledge_context,
        role,
    )
    result.citations.extend(knowledge_resolution.citations)
    result.invalid.extend(knowledge_resolution.invalid)
    result.duplicates.extend(knowledge_resolution.duplicates)
    return result


def _initial_messages(
    question: str,
    history: list[ChatMessage] | None,
    current_date: date,
    prior_business_evidence: list[dict[str, Any]] | None = None,
    *,
    enable_planning_optimization: bool = False,
) -> list[ChatMessage]:
    system_prompt = (
        AGENTIC_PLANNING_DECIDE_SYSTEM_PROMPT
        if enable_planning_optimization
        else AGENTIC_DECIDE_SYSTEM_PROMPT
    )
    messages = [ChatMessage(role=ChatRole.SYSTEM, content=system_prompt)]
    if prior_business_evidence:
        facts = [
            {
                "tool_name": evidence.get("tool_name"),
                "arguments": evidence.get("arguments"),
                "result": evidence.get("result"),
            }
            for evidence in prior_business_evidence[-4:]
            if evidence.get("status") == AgentStatus.SUCCESS.value
        ]
        if facts:
            messages.append(
                ChatMessage(
                    role=ChatRole.SYSTEM,
                    content=(
                        "会话中已确认的业务事实（可用于回答指代和上下文延续，"
                        "需要最新数据时仍可重新调用工具）：\n"
                        + json.dumps(facts, ensure_ascii=False, default=str)
                    ),
                )
            )
    if history:
        messages.extend(history)
    messages.append(
        ChatMessage(
            role=ChatRole.USER,
            content=(
                f"当前业务日期：{current_date.isoformat()}"
                f"（当前年份 {current_date.year}）\n"
                f"用户请求：{question.strip()}"
            ),
        )
    )
    return messages


def _tool_observation(
    *,
    tool_name: str,
    arguments: dict[str, Any],
    status: str,
    result: Any = None,
    error: str | None = None,
    query: str | None = None,
    retrieval_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    observation: dict[str, Any] = {
        "type": "knowledge" if tool_name == ToolName.SEARCH_KNOWLEDGE.value else "business",
        "tool_name": tool_name,
        "arguments": arguments,
        "status": status,
    }
    if result is not None:
        if tool_name == ToolName.SEARCH_KNOWLEDGE.value and isinstance(result, RetrievalResult):
            observation["query"] = result.query
            observation["chunk_ids"] = [chunk.chunk_id for chunk in result.chunks]
            observation["evidence"] = [
                {
                    "chunk_id": chunk.chunk_id,
                    "title": chunk.title,
                    "section": chunk.section,
                    "content": chunk.content[:800],
                }
                for chunk in result.chunks
            ]
            observation["retrieval_details"] = result.retrieval_details
        else:
            observation["result"] = result
    if error:
        observation["error"] = error
    if query:
        observation["query"] = query
    if retrieval_details is not None:
        observation["retrieval_details"] = retrieval_details
    return observation


def _decide_node(state: AgenticState, deps: AgentDependencies) -> AgenticState:
    started = time.perf_counter()
    control = deps.request_control
    check_request_control(control)
    enabled = bool(
        state.get("enable_evidence_termination", deps.enable_evidence_termination)
    )
    planning_enabled = bool(
        state.get("enable_planning_optimization", deps.enable_planning_optimization)
    )
    iteration = state.get("iteration_count", 0)
    usage = dict(state.get("token_usage", {}))
    usage_available = dict(state.get("token_usage_available", {}))
    latencies = dict(state.get("latencies_ms", {}))
    termination_reason = state.get("termination_reason")
    early_termination = bool(state.get("early_termination_triggered", False))
    if iteration >= MAX_DECISIONS:
        elapsed = 1000 * (time.perf_counter() - started)
        return {
            "iteration_count": iteration,
            "pending_tool_calls": [],
            "status": AgentStatus.BUDGET_EXHAUSTED,
            "error": f"已达到最大决策轮数 {MAX_DECISIONS}",
            "termination_reason": (
                "budget_exhausted" if enabled else termination_reason
            ),
            "early_termination_triggered": early_termination,
            "execution_trace": _trace(
                state,
                node="decide",
                status="budget_exhausted",
                iteration=iteration,
                decision_limit=MAX_DECISIONS,
                elapsed_ms=round(elapsed, 3),
            ),
        }
    iteration += 1

    messages_for_call = list(state["messages"])
    if planning_enabled:
        messages_for_call.append(
            ChatMessage(
                role=ChatRole.SYSTEM,
                content=planning_status_text(state["question"], state, deps),
            )
        )
    try:
        check_request_control(control)
        response = call_with_request_control(
            deps.llm_client.chat_with_tools,
            messages_for_call,
            TOOL_SPECS,
            temperature=0.0,
            request_control=control,
        )
        check_request_control(control)
    except RequestControlError:
        raise
    except Exception as error:  # noqa: BLE001 - 决策失败必须显式返回
        elapsed = 1000 * (time.perf_counter() - started)
        return {
            "iteration_count": iteration,
            "pending_tool_calls": [],
            "status": AgentStatus.ERROR,
            "error": f"Agent 决策失败：{type(error).__name__}: {str(error)[:200]}",
            "termination_reason": "error" if enabled else termination_reason,
            "early_termination_triggered": early_termination,
            "execution_trace": _trace(
                state,
                node="decide",
                status="error",
                iteration=iteration,
                elapsed_ms=round(elapsed, 3),
            ),
        }

    _record_llm_usage(usage, usage_available, "agent_decide", response.usage)
    calls = list(response.tool_calls)
    elapsed = 1000 * (time.perf_counter() - started)
    latencies["decide_ms"] = round(
        latencies.get("decide_ms", 0.0) + elapsed, 3
    )
    planning_suppressed = 0
    if planning_enabled:
        kept_calls: list[ToolCall] = []
        batch_has_approval = any(
            call.name == ToolName.GET_APPROVAL_STATUS.value for call in calls
        )
        for call in calls:
            suppress, _ = should_suppress_unnecessary_call(
                tool_name=call.name,
                question=state["question"],
                state=state,
                approval_pending=batch_has_approval,
            )
            if not suppress:
                kept_calls.append(call)
            else:
                planning_suppressed += 1
        calls = kept_calls
        if not calls:
            missing = [
                item
                for item in missing_required_facts(state["question"], state, deps)
                if item.tool_name is not None
            ]
            if missing:
                fact = missing[0]
                calls = [
                    ToolCall(
                        id=f"plan-{iteration}-1",
                        name=str(fact.tool_name),
                        arguments=dict(fact.arguments),
                    )
                ]

    if not enabled:
        messages = list(state["messages"])
        if response.content.strip() or calls:
            messages.append(
                ChatMessage(
                    role=ChatRole.ASSISTANT,
                    content=response.content,
                    tool_calls=calls or None,
                )
            )
        if not calls:
            updates: dict[str, Any] = {
                "messages": messages,
                "iteration_count": iteration,
                "pending_tool_calls": [],
                "token_usage": usage,
                "token_usage_available": usage_available,
                "latencies_ms": latencies,
                "execution_trace": _trace(
                    state,
                    node="decide",
                    status="no_tool_calls",
                    iteration=iteration,
                    elapsed_ms=round(elapsed, 3),
                ),
            }
            if planning_suppressed:
                updates["tool_call_count"] = state.get("tool_call_count", 0) + planning_suppressed
                updates["skipped_tool_call_count"] = (
                    state.get("skipped_tool_call_count", 0) + planning_suppressed
                )
            return updates

        tool_count = (
            state.get("tool_call_count", 0) + len(calls) + planning_suppressed
        )
        requested_retrieval_count = state.get(
            "requested_retrieval_count", 0
        ) + sum(
            1 for call in calls if call.name == ToolName.SEARCH_KNOWLEDGE.value
        )
        if tool_count > MAX_TOOL_CALLS or requested_retrieval_count > MAX_RETRIEVALS:
            return {
                "messages": messages,
                "iteration_count": iteration,
                "pending_tool_calls": [],
                "tool_call_count": tool_count,
                "skipped_tool_call_count": state.get(
                    "skipped_tool_call_count", 0
                )
                + len(calls)
                + planning_suppressed,
                "requested_retrieval_count": requested_retrieval_count,
                "status": AgentStatus.BUDGET_EXHAUSTED,
                "error": "工具调用或知识检索预算已耗尽",
                "token_usage": usage,
                "token_usage_available": usage_available,
                "latencies_ms": latencies,
                "execution_trace": _trace(
                    state,
                    node="decide",
                    status="budget_exhausted",
                    iteration=iteration,
                    proposed_tool_calls=len(calls),
                    elapsed_ms=round(elapsed, 3),
                ),
            }

        return {
            "messages": messages,
            "iteration_count": iteration,
            "pending_tool_calls": calls,
            "tool_call_count": tool_count,
            "skipped_tool_call_count": state.get(
                "skipped_tool_call_count", 0
            )
            + planning_suppressed,
            "requested_retrieval_count": requested_retrieval_count,
            "token_usage": usage,
            "token_usage_available": usage_available,
            "latencies_ms": latencies,
            "execution_trace": _trace(
                state,
                node="decide",
                status="tool_calls",
                iteration=iteration,
                proposed_tool_calls=len(calls),
                elapsed_ms=round(elapsed, 3),
            ),
        }

    knowledge_present = bool(state.get("knowledge_evidence", []))
    business_present = any(
        evidence.get("status") == AgentStatus.SUCCESS.value
        for evidence in state.get("business_evidence", [])
    )
    if not calls:
        messages = list(state["messages"])
        if response.content.strip():
            messages.append(
                ChatMessage(
                    role=ChatRole.ASSISTANT,
                    content=response.content,
                )
            )
        if termination_reason is None:
            termination_reason = (
                "evidence_sufficient"
                if (knowledge_present or business_present)
                else "model_finished"
            )
        updates = {
            "messages": messages,
            "iteration_count": iteration,
            "pending_tool_calls": [],
            "token_usage": usage,
            "token_usage_available": usage_available,
            "latencies_ms": latencies,
            "termination_reason": termination_reason,
            "early_termination_triggered": early_termination,
            "execution_trace": _trace(
                state,
                node="decide",
                status="no_tool_calls",
                iteration=iteration,
                termination_reason=termination_reason,
                elapsed_ms=round(elapsed, 3),
            ),
        }
        if planning_suppressed:
            updates["tool_call_count"] = state.get("tool_call_count", 0) + planning_suppressed
            updates["skipped_tool_call_count"] = (
                state.get("skipped_tool_call_count", 0) + planning_suppressed
            )
        return updates

    seen = set(state.get("seen_tool_calls", []))
    knowledge_exhausted = bool(state.get("knowledge_retrieval_exhausted", False))
    active_calls: list[ToolCall] = []
    suppressed: list[dict[str, Any]] = []
    batch_keys: set[str] = set()
    for call in calls:
        if call.name == ToolName.SEARCH_KNOWLEDGE.value:
            key = _call_key(call, state, deps)
            is_duplicate = key in seen or key in batch_keys
            if is_duplicate or knowledge_exhausted:
                suppressed.append(
                    {
                        "call": call,
                        "key": key,
                        "duplicate": is_duplicate,
                        "status": (
                            "suppressed_duplicate_retrieval"
                            if is_duplicate
                            else "suppressed_knowledge_exhausted"
                        ),
                    }
                )
                continue
            batch_keys.add(key)
        active_calls.append(call)

    requested_tool_count = (
        state.get("tool_call_count", 0) + len(calls) + planning_suppressed
    )
    requested_retrieval_count = state.get(
        "requested_retrieval_count", 0
    ) + sum(1 for call in calls if call.name == ToolName.SEARCH_KNOWLEDGE.value)
    scheduled_tool_count = state.get("scheduled_tool_call_count", 0) + len(
        active_calls
    )
    scheduled_retrieval_count = state.get("scheduled_retrieval_count", 0) + sum(
        1
        for call in active_calls
        if call.name == ToolName.SEARCH_KNOWLEDGE.value
    )
    skipped_count = (
        state.get("skipped_tool_call_count", 0)
        + len(suppressed)
        + planning_suppressed
    )
    duplicate_count = state.get("duplicate_tool_call_count", 0) + sum(
        1 for item in suppressed if item["duplicate"]
    )
    repeated_count = state.get("repeated_retrieval_count", 0) + len(suppressed)
    if suppressed:
        early_termination = True
        knowledge_exhausted = True
        if termination_reason is None:
            termination_reason = (
                "duplicate_retrieval"
                if any(item["duplicate"] for item in suppressed)
                else "no_new_evidence"
            )
    suppressed_trace = [
        {
            "node": "decide",
            "tool_name": ToolName.SEARCH_KNOWLEDGE.value,
            "status": item["status"],
            "query": (
                str(item["call"].arguments.get("query") or "").strip() or None
                if isinstance(item["call"].arguments, dict)
                else None
            ),
            "reason": (
                "相同检索问题已执行过，抑制重复检索"
                if item["duplicate"]
                else "知识检索已因无新增证据终止"
            ),
            "iteration": iteration,
            "elapsed_ms": round(elapsed, 3),
        }
        for item in suppressed
    ]
    base_trace = [*state.get("execution_trace", []), *suppressed_trace]
    base_updates: dict[str, Any] = {
        "iteration_count": iteration,
        "tool_call_count": requested_tool_count,
        "requested_retrieval_count": requested_retrieval_count,
        "skipped_tool_call_count": skipped_count,
        "duplicate_tool_call_count": duplicate_count,
        "repeated_retrieval_count": repeated_count,
        "knowledge_retrieval_exhausted": knowledge_exhausted,
        "termination_reason": termination_reason,
        "early_termination_triggered": early_termination,
        "scheduled_tool_call_count": scheduled_tool_count,
        "scheduled_retrieval_count": scheduled_retrieval_count,
        "token_usage": usage,
        "token_usage_available": usage_available,
        "latencies_ms": latencies,
    }

    if (
        scheduled_tool_count > MAX_TOOL_CALLS
        or scheduled_retrieval_count > MAX_RETRIEVALS
    ):
        return {
            **base_updates,
            "messages": list(state["messages"]),
            "pending_tool_calls": [],
            "skipped_tool_call_count": skipped_count + len(active_calls),
            "status": AgentStatus.BUDGET_EXHAUSTED,
            "error": "工具调用或知识检索预算已耗尽",
            "termination_reason": "budget_exhausted",
            "execution_trace": [
                *base_trace,
                {
                    "node": "decide",
                    "status": "budget_exhausted",
                    "iteration": iteration,
                    "proposed_tool_calls": len(calls),
                    "active_tool_calls": len(active_calls),
                    "suppressed_retrieval_calls": len(suppressed),
                    "elapsed_ms": round(elapsed, 3),
                },
            ],
        }

    messages = list(state["messages"])
    if response.content.strip() or active_calls:
        messages.append(
            ChatMessage(
                role=ChatRole.ASSISTANT,
                content=response.content,
                tool_calls=active_calls or None,
            )
        )
    if not active_calls:
        return {
            **base_updates,
            "messages": messages,
            "pending_tool_calls": [],
            "execution_trace": [
                *base_trace,
                {
                    "node": "decide",
                    "status": "knowledge_terminated",
                    "iteration": iteration,
                    "proposed_tool_calls": len(calls),
                    "active_tool_calls": 0,
                    "suppressed_retrieval_calls": len(suppressed),
                    "termination_reason": termination_reason,
                    "elapsed_ms": round(elapsed, 3),
                },
            ],
        }

    return {
        **base_updates,
        "messages": messages,
        "pending_tool_calls": active_calls,
        "execution_trace": [
            *base_trace,
            {
                "node": "decide",
                "status": "tool_calls",
                "iteration": iteration,
                "proposed_tool_calls": len(calls),
                "active_tool_calls": len(active_calls),
                "suppressed_retrieval_calls": len(suppressed),
                "termination_reason": termination_reason,
                "elapsed_ms": round(elapsed, 3),
            },
        ],
    }


def _execute_tools_node(state: AgenticState, deps: AgentDependencies) -> AgenticState:
    started = time.perf_counter()
    control = deps.request_control
    sink = deps.event_sink
    check_request_control(control)
    pending = state.get("pending_tool_calls", [])
    require_confirmation = bool(state.get("require_confirmation", False))
    confirmation_status = state.get("confirmation_status")
    confirmation_trace: dict[str, Any] | None = None
    if (
        require_confirmation
        and confirmation_status is None
        and any(
            call.name != ToolName.SEARCH_KNOWLEDGE.value for call in pending
        )
    ):
        decision = interrupt(
            {
                "type": "business_query_confirmation",
                "message": "即将执行敏感业务查询，请确认是否继续。",
                "tool_names": [
                    call.name
                    for call in pending
                    if call.name != ToolName.SEARCH_KNOWLEDGE.value
                ],
            }
        )
        approved = (
            bool(decision.get("approved"))
            if isinstance(decision, dict)
            else bool(decision)
        )
        if not approved:
            elapsed = 1000 * (time.perf_counter() - started)
            latencies = dict(state.get("latencies_ms", {}))
            latencies["execute_ms"] = round(
                latencies.get("execute_ms", 0.0) + elapsed, 3
            )
            return {
                "pending_tool_calls": [],
                "status": AgentStatus.CANCELLED,
                "answer": "已取消本次业务查询。",
                "confirmation_status": "rejected",
                "latencies_ms": latencies,
                "execution_trace": _trace(
                    state,
                    node="execute_tools",
                    status="confirmation_rejected",
                    elapsed_ms=round(elapsed, 3),
                ),
            }
        confirmation_status = "approved"
        confirmation_trace = {
            "node": "execute_tools",
            "status": "confirmation_approved",
            "elapsed_ms": round(
                1000 * (time.perf_counter() - started), 3
            ),
        }
    messages = list(state.get("messages", []))
    observations = list(state.get("observations", []))
    knowledge = list(state.get("knowledge_evidence", []))
    knowledge_ids = {chunk.chunk_id for chunk in knowledge}
    business = list(state.get("business_evidence", []))
    seen = set(state.get("seen_tool_calls", []))
    status = state.get("status")
    error = state.get("error")
    usage = dict(state.get("token_usage", {}))
    usage_available = dict(state.get("token_usage_available", {}))
    executed_count = state.get("executed_tool_call_count", 0)
    skipped_count = state.get("skipped_tool_call_count", 0)
    duplicate_count = state.get("duplicate_tool_call_count", 0)
    retrieval_count = state.get("retrieval_count", 0)
    enabled = bool(
        state.get("enable_evidence_termination", deps.enable_evidence_termination)
    )
    initial_exhausted = bool(state.get("knowledge_retrieval_exhausted", False))
    knowledge_retrieval_exhausted = initial_exhausted
    termination_reason = state.get("termination_reason")
    repeated_retrieval_count = state.get("repeated_retrieval_count", 0)
    no_progress_count = state.get("no_progress_count", 0)
    early_termination_triggered = bool(
        state.get("early_termination_triggered", False)
    )
    business_seen = set(state.get("business_fact_keys", []))
    business_new_fact_count = state.get("business_new_fact_count", 0)
    business_duplicate_fact_count = state.get("business_duplicate_fact_count", 0)
    business_failed_query_count = state.get("business_failed_query_count", 0)
    last_batch_had_business_tool = any(
        call.name != ToolName.SEARCH_KNOWLEDGE.value for call in pending
    )
    trace: list[dict[str, Any]] = (
        [confirmation_trace] if confirmation_trace is not None else []
    )

    for call in pending:
        tool_started = time.perf_counter()
        check_request_control(control)
        if status in TERMINAL_STATUSES:
            skipped_count += 1
            observation = _tool_observation(
                tool_name=call.name,
                arguments=call.arguments,
                status="skipped",
                error=f"上游状态 {status.value} 已终止执行",
            )
            messages.append(
                ChatMessage(
                    role=ChatRole.TOOL,
                    content=json.dumps(observation, ensure_ascii=False, default=str),
                    tool_call_id=call.id,
                )
            )
            trace.append(
                {
                    "node": "execute_tools",
                    "tool_name": call.name,
                    "status": "skipped",
                    "elapsed_ms": round(
                        1000 * (time.perf_counter() - tool_started), 3
                    ),
                }
            )
            continue

        key = _call_key(call, state, deps)
        if key in seen:
            skipped_count += 1
            duplicate_count += 1
            observation = _tool_observation(
                tool_name=call.name,
                arguments=call.arguments,
                status="duplicate_skipped",
                error="相同工具与参数已执行过",
            )
            trace.append(
                {
                    "node": "execute_tools",
                    "tool_name": call.name,
                    "status": "duplicate_skipped",
                    "elapsed_ms": round(
                        1000 * (time.perf_counter() - tool_started), 3
                    ),
                }
            )
        else:
            seen.add(key)
            try:
                tool_name = ToolName(call.name)
            except ValueError:
                skipped_count += 1
                observation = _tool_observation(
                    tool_name=call.name,
                    arguments=call.arguments,
                    status=AgentStatus.UNSUPPORTED.value,
                    error="未知工具",
                )
                status = AgentStatus.UNSUPPORTED
                error = observation["error"]
                trace.append(
                    {
                        "node": "execute_tools",
                        "tool_name": call.name,
                        "status": "unknown_tool",
                        "elapsed_ms": round(
                            1000 * (time.perf_counter() - tool_started), 3
                        ),
                    }
                )
            else:
                if tool_name == ToolName.SEARCH_KNOWLEDGE:
                    returned_ids: list[str] = []
                    new_ids: list[str] = []
                    new_chunk_details: list[dict[str, Any]] = []
                    new_document_sections: list[str] = []
                    duplicate_evidence_count = 0
                    rerank_status = None
                    retrieval_usage: dict[str, int] = {}
                    raw_query = (
                        call.arguments.get("query")
                        if isinstance(call.arguments, dict)
                        else None
                    )
                    requested_query = (
                        str(raw_query).strip()
                        if isinstance(raw_query, str) and raw_query.strip()
                        else None
                    )
                    try:
                        knowledge_args = SearchKnowledgeArgs.model_validate(
                            call.arguments
                        )
                    except ValidationError:
                        skipped_count += 1
                        observation = _tool_observation(
                            tool_name=tool_name.value,
                            arguments=call.arguments,
                            status=AgentStatus.CLARIFICATION_REQUIRED.value,
                            error="检索参数格式不正确",
                        )
                        status = AgentStatus.CLARIFICATION_REQUIRED
                        error = observation["error"]
                    else:
                        query = (knowledge_args.query or "").strip() or state["question"]
                        executed_count += 1
                        retrieval_count += 1
                        tool_started = time.perf_counter()
                        emit_event(
                            sink,
                            EventType.TOOL_STARTED,
                            {"tool_name": tool_name.value},
                        )
                        try:
                            check_request_control(control)
                            retrieval = call_with_request_control(
                                deps.rag_pipeline.retrieve,
                                query,
                                deps.user_context.role,
                                top_k=deps.top_k,
                                mode="advanced",
                                request_control=control,
                                event_sink=sink,
                            )
                            check_request_control(control)
                        except RequestControlError as exc:
                            emit_event(
                                sink,
                                EventType.TOOL_FINISHED,
                                {
                                    "tool_name": tool_name.value,
                                    "status": exc.code,
                                    "elapsed_ms": round(
                                        1000 * (time.perf_counter() - tool_started),
                                        3,
                                    ),
                                    "error_category": exc.code,
                                },
                            )
                            raise
                        except Exception as exc:  # noqa: BLE001 - 检索初始化/执行失败
                            status = AgentStatus.ERROR
                            error = f"{type(exc).__name__}: {str(exc)[:200]}"
                            observation = _tool_observation(
                                tool_name=tool_name.value,
                                arguments=call.arguments,
                                status=AgentStatus.ERROR.value,
                                error=error,
                                query=query,
                            )
                            emit_event(
                                sink,
                                EventType.TOOL_FINISHED,
                                {
                                    "tool_name": tool_name.value,
                                    "status": "error",
                                    "elapsed_ms": round(
                                        1000 * (time.perf_counter() - tool_started),
                                        3,
                                    ),
                                    "error_category": type(exc).__name__,
                                },
                            )
                        else:
                            emit_event(
                                sink,
                                EventType.TOOL_FINISHED,
                                {
                                    "tool_name": tool_name.value,
                                    "status": retrieval.status,
                                    "elapsed_ms": round(
                                        1000 * (time.perf_counter() - tool_started),
                                        3,
                                    ),
                                },
                            )
                            retrieval_usage = dict(retrieval.token_usage)
                            _record_retrieval_usage(
                                usage,
                                usage_available,
                                retrieval.token_usage,
                                retrieval.token_usage_available,
                            )
                            details = retrieval.retrieval_details or {}
                            rerank_status = details.get("rerank_status")
                            returned_ids = [
                                chunk.chunk_id for chunk in retrieval.chunks
                            ]
                            for chunk in retrieval.chunks:
                                if chunk.chunk_id in knowledge_ids:
                                    duplicate_evidence_count += 1
                                else:
                                    knowledge.append(chunk)
                                    knowledge_ids.add(chunk.chunk_id)
                                    new_ids.append(chunk.chunk_id)
                                    new_chunk_details.append(
                                        {
                                            "chunk_id": chunk.chunk_id,
                                            "document_id": chunk.document_id,
                                            "section": chunk.section,
                                            "version": chunk.version,
                                        }
                                    )
                                    section_label = (
                                        f"{chunk.document_id}/"
                                        f"{chunk.section or ''}@{chunk.version}"
                                    )
                                    if section_label not in new_document_sections:
                                        new_document_sections.append(section_label)
                            observation = _tool_observation(
                                tool_name=tool_name.value,
                                arguments=call.arguments,
                                status=retrieval.status,
                                result=retrieval,
                                error=retrieval.error,
                                query=query,
                            )
                            observation["new_chunk_ids"] = new_ids
                            observation["duplicate_evidence_count"] = (
                                duplicate_evidence_count
                            )
                            observation["retrieval_token_usage"] = retrieval_usage
                            if retrieval.status == "error":
                                status = AgentStatus.ERROR
                                error = retrieval.error
                            else:
                                if new_ids:
                                    no_progress_count = 0
                                    if enabled and not initial_exhausted:
                                        knowledge_retrieval_exhausted = False
                                        if termination_reason == "no_new_evidence":
                                            termination_reason = None
                                else:
                                    no_progress_count += 1
                                    repeated_retrieval_count += 1
                                if enabled and not new_ids:
                                    knowledge_retrieval_exhausted = True
                                    early_termination_triggered = True
                                    if termination_reason is None:
                                        termination_reason = "no_new_evidence"
                            if (
                                enabled
                                and retrieval.status == "error"
                                and termination_reason is None
                            ):
                                termination_reason = "error"
                    trace.append(
                        {
                            "node": "execute_tools",
                            "tool_name": tool_name.value,
                            "query": observation.get("query"),
                            "requested_query": requested_query,
                            "normalized_query": observation.get("query"),
                            "returned_chunk_ids": returned_ids,
                            "new_chunk_ids": new_ids,
                            "returned_chunk_count": len(returned_ids),
                            "new_chunk_count": len(new_ids),
                            "new_chunks": new_chunk_details,
                            "new_document_sections": new_document_sections,
                            "duplicate_evidence_count": duplicate_evidence_count,
                            "no_progress_count_after": no_progress_count,
                            "repeated_retrieval_count_after": repeated_retrieval_count,
                            "requested_retrieval_count_after": state.get(
                                "requested_retrieval_count", 0
                            ),
                            "retrieval_count_after": retrieval_count,
                            "rerank_status": rerank_status,
                            "retrieval_token_usage": retrieval_usage,
                            "termination_reason": termination_reason,
                            "status": observation["status"],
                            "elapsed_ms": round(
                                1000 * (time.perf_counter() - tool_started), 3
                            ),
                        }
                    )
                else:
                    arguments = dict(call.arguments)
                    if tool_name == ToolName.GET_LEAVE_BALANCE:
                        requested_year, ambiguous = resolve_year_from_question(
                            state["question"],
                            deps.current_date,
                            deps.default_year,
                        )
                        if ambiguous:
                            skipped_count += 1
                            observation = _tool_observation(
                                tool_name=tool_name.value,
                                arguments=arguments,
                                status=AgentStatus.CLARIFICATION_REQUIRED.value,
                                error="请明确要查询哪一年的年假余额",
                            )
                            status = AgentStatus.CLARIFICATION_REQUIRED
                            error = observation["error"]
                            messages.append(
                                ChatMessage(
                                    role=ChatRole.TOOL,
                                    content=json.dumps(
                                        observation,
                                        ensure_ascii=False,
                                        default=str,
                                    ),
                                    tool_call_id=call.id,
                                )
                            )
                            observations.append(observation)
                            trace.append(
                                {
                                    "node": "execute_tools",
                                    "tool_name": tool_name.value,
                                    "status": "ambiguous_year",
                                    "elapsed_ms": round(
                                        1000 * (time.perf_counter() - tool_started),
                                        3,
                                    ),
                                }
                            )
                            continue
                        arguments["year"] = requested_year
                        if requested_year is None:
                            arguments.pop("year", None)

                    if tool_name in {
                        ToolName.GET_EXPENSE_CLAIMS,
                        ToolName.GET_LEAVE_RECORDS,
                    }:
                        explicit_limit = explicit_list_limit(state["question"])
                        if explicit_limit is not None:
                            arguments["limit"] = explicit_limit
                    model = BUSINESS_ARG_MODELS.get(tool_name)
                    try:
                        if model is None:
                            raise ValueError("未知业务工具")
                        validated = model.model_validate(arguments)
                    except (ValidationError, ValueError) as exc:
                        skipped_count += 1
                        observation = _tool_observation(
                            tool_name=tool_name.value,
                            arguments=arguments,
                            status=AgentStatus.CLARIFICATION_REQUIRED.value,
                            error=str(exc)[:200],
                        )
                        status = AgentStatus.CLARIFICATION_REQUIRED
                        error = observation["error"]
                    else:
                        arguments = validated.model_dump(
                            mode="json", exclude_none=True
                        )
                        executed_count += 1
                        tool_started = time.perf_counter()
                        emit_event(
                            sink,
                            EventType.TOOL_STARTED,
                            {"tool_name": tool_name.value},
                        )
                        try:
                            check_request_control(control)
                            result = _execute_business_tool(
                                deps, tool_name, arguments
                            )
                            check_request_control(control)
                        except RequestControlError as exc:
                            emit_event(
                                sink,
                                EventType.TOOL_FINISHED,
                                {
                                    "tool_name": tool_name.value,
                                    "status": exc.code,
                                    "elapsed_ms": round(
                                        1000 * (time.perf_counter() - tool_started),
                                        3,
                                    ),
                                    "error_category": exc.code,
                                },
                            )
                            raise
                        except Exception as exc:  # noqa: BLE001 - 统一映射业务错误
                            from enterpriseagent.db.client import DatabaseError
                            from enterpriseagent.tools.business import (
                                BusinessPermissionError,
                                BusinessRecordNotFound,
                            )

                            if isinstance(exc, BusinessPermissionError):
                                status = AgentStatus.PERMISSION_DENIED
                            elif isinstance(exc, BusinessRecordNotFound):
                                status = AgentStatus.NOT_FOUND
                            elif isinstance(exc, DatabaseError):
                                status = AgentStatus.ERROR
                            else:
                                status = AgentStatus.ERROR
                            error = str(exc)
                            observation = _tool_observation(
                                tool_name=tool_name.value,
                                arguments=arguments,
                                status=status.value,
                                error=error,
                            )
                            emit_event(
                                sink,
                                EventType.TOOL_FINISHED,
                                {
                                    "tool_name": tool_name.value,
                                    "status": status.value,
                                    "elapsed_ms": round(
                                        1000 * (time.perf_counter() - tool_started),
                                        3,
                                    ),
                                    "error_category": type(exc).__name__,
                                },
                            )
                        else:
                            observation = _tool_observation(
                                tool_name=tool_name.value,
                                arguments=arguments,
                                status=AgentStatus.SUCCESS.value,
                                result=result,
                            )
                            emit_event(
                                sink,
                                EventType.TOOL_FINISHED,
                                {
                                    "tool_name": tool_name.value,
                                    "status": AgentStatus.SUCCESS.value,
                                    "elapsed_ms": round(
                                        1000 * (time.perf_counter() - tool_started),
                                        3,
                                    ),
                                },
                            )
                            if (
                                tool_name == ToolName.GET_EXPENSE_CLAIMS
                                and isinstance(result, list)
                            ):
                                observation["computed"] = summarize_expense_claims(
                                    result
                                )
                    new_fact_count = 0
                    duplicate_fact_count = 0
                    failed_query = False
                    if observation["status"] == AgentStatus.SUCCESS.value:
                        fact_keys = _business_fact_keys(
                            tool_name, observation.get("result")
                        )
                        new_keys = fact_keys - business_seen
                        duplicate_keys = fact_keys & business_seen
                        business_seen.update(fact_keys)
                        business_new_fact_count += len(new_keys)
                        business_duplicate_fact_count += len(duplicate_keys)
                        new_fact_count = len(new_keys)
                        duplicate_fact_count = len(duplicate_keys)
                    else:
                        failed_query = observation["status"] not in {
                            AgentStatus.SUCCESS.value,
                            AgentStatus.NOT_FOUND.value,
                        }
                        if failed_query:
                            business_failed_query_count += 1
                    observation["new_fact_count"] = new_fact_count
                    observation["duplicate_fact_count"] = duplicate_fact_count
                    observation["failed_query"] = failed_query
                    trace.append(
                        {
                            "node": "execute_tools",
                            "tool_name": tool_name.value,
                            "arguments": arguments,
                            "status": observation["status"],
                            "new_fact_count": new_fact_count,
                            "duplicate_fact_count": duplicate_fact_count,
                            "failed_query": failed_query,
                            "elapsed_ms": round(
                                1000 * (time.perf_counter() - tool_started), 3
                            ),
                        }
                    )
                    if tool_name != ToolName.SEARCH_KNOWLEDGE:
                        business.append(
                            {
                                "tool_name": tool_name.value,
                                "arguments": arguments,
                                "status": observation["status"],
                                "result": observation.get("result"),
                                "computed": observation.get("computed"),
                                "error": observation.get("error"),
                                "new_fact_count": new_fact_count,
                                "duplicate_fact_count": duplicate_fact_count,
                                "failed_query": failed_query,
                                "captured_at": time.time(),
                            }
                        )

        observations.append(observation)
        messages.append(
            ChatMessage(
                role=ChatRole.TOOL,
                content=json.dumps(observation, ensure_ascii=False, default=str),
                tool_call_id=call.id,
            )
        )

    check_request_control(control)
    elapsed = 1000 * (time.perf_counter() - started)
    latencies = dict(state.get("latencies_ms", {}))
    latencies["execute_ms"] = round(latencies.get("execute_ms", 0.0) + elapsed, 3)
    return {
        "messages": messages,
        "pending_tool_calls": [],
        "observations": observations,
        "knowledge_evidence": knowledge,
        "business_evidence": business,
        "seen_tool_calls": sorted(seen),
        "executed_tool_call_count": executed_count,
        "skipped_tool_call_count": skipped_count,
        "duplicate_tool_call_count": duplicate_count,
        "retrieval_count": retrieval_count,
        "status": status,
        "error": error,
        "token_usage": usage,
        "token_usage_available": usage_available,
        "latencies_ms": latencies,
        "knowledge_retrieval_exhausted": knowledge_retrieval_exhausted,
        "termination_reason": termination_reason,
        "repeated_retrieval_count": repeated_retrieval_count,
        "no_progress_count": no_progress_count,
        "early_termination_triggered": early_termination_triggered,
        "business_fact_keys": sorted(business_seen),
        "business_new_fact_count": business_new_fact_count,
        "business_duplicate_fact_count": business_duplicate_fact_count,
        "business_failed_query_count": business_failed_query_count,
        "last_batch_had_business_tool": last_batch_had_business_tool,
        "confirmation_status": confirmation_status,
        "execution_trace": [*state.get("execution_trace", []), *trace],
    }


def _fallback_response(
    state: AgenticState,
    deps: AgentDependencies,
) -> AgenticState:
    control = deps.request_control
    check_request_control(control)
    draft = ""
    for message in reversed(state.get("messages", [])):
        if message.role == ChatRole.ASSISTANT and message.content.strip():
            draft = message.content
            break
    try:
        response = call_with_request_control(
            deps.llm_client.structured_chat,
            build_fallback_messages(
                state["question"],
                draft,
                deps.current_date,
            ),
            FallbackDecision,
            temperature=0.0,
            request_control=control,
        )
        check_request_control(control)
    except RequestControlError:
        raise
    except Exception as error:  # noqa: BLE001 - 最终分类失败显式返回
        return {
            "status": AgentStatus.ERROR,
            "answer": "Agent 处理失败，请稍后重试。",
            "error": f"{type(error).__name__}: {str(error)[:200]}",
        }
    intent = AgentIntent(response.data.intent)
    status = {
        AgentIntent.DIRECT: AgentStatus.SUCCESS,
        AgentIntent.CLARIFICATION: AgentStatus.CLARIFICATION_REQUIRED,
        AgentIntent.UNSUPPORTED: AgentStatus.UNSUPPORTED,
    }[intent]
    usage = dict(state.get("token_usage", {}))
    usage_available = dict(state.get("token_usage_available", {}))
    _record_llm_usage(usage, usage_available, "agent_fallback", response.usage)
    return {
        "status": status,
        "answer": response.data.message,
        "token_usage": usage,
        "token_usage_available": usage_available,
        "evidence_stats": _evidence_stats(
            state.get("knowledge_evidence", []),
            state.get("business_evidence", []),
        ),
    }


def _respond_node(state: AgenticState, deps: AgentDependencies) -> AgenticState:
    started = time.perf_counter()
    control = deps.request_control
    check_request_control(control)
    status = state.get("status")
    knowledge = state.get("knowledge_evidence", [])
    business_evidence = state.get("business_evidence", [])

    if status in {
        AgentStatus.PERMISSION_DENIED,
        AgentStatus.NOT_FOUND,
        AgentStatus.ERROR,
        AgentStatus.BUDGET_EXHAUSTED,
        AgentStatus.UNSUPPORTED,
        AgentStatus.CANCELLED,
        AgentStatus.DEADLINE_EXCEEDED,
    }:
        if status == AgentStatus.PERMISSION_DENIED:
            answer = "当前身份无权访问该业务数据。"
        elif status == AgentStatus.NOT_FOUND:
            answer = state.get("error") or "未找到对应业务记录。"
        elif status == AgentStatus.BUDGET_EXHAUSTED:
            answer = "工具调用或检索预算已耗尽，未能完成回答。"
        elif status == AgentStatus.UNSUPPORTED:
            answer = state.get("answer") or "当前阶段不支持该请求。"
        elif status == AgentStatus.CANCELLED:
            answer = state.get("answer") or "已取消本次业务查询。"
        elif status == AgentStatus.DEADLINE_EXCEEDED:
            answer = "请求处理超时，请稍后重试。"
        else:
            answer = "Agent 执行失败，请稍后重试。"
        updates: AgenticState = {
            "answer": answer,
            "citations": [],
            "business_sources": [],
            "status": status,
            "knowledge_chunks": knowledge,
            "business_evidence": business_evidence,
            "evidence_stats": _evidence_stats(knowledge, business_evidence),
        }
    elif status == AgentStatus.CLARIFICATION_REQUIRED:
        updates = {
            "answer": state.get("answer")
            or state.get("error")
            or "请补充必要信息后重试。",
            "citations": [],
            "business_sources": [],
            "status": status,
            "knowledge_chunks": knowledge,
            "business_evidence": business_evidence,
            "evidence_stats": _evidence_stats(knowledge, business_evidence),
        }
    elif not knowledge and not business_evidence:
        if state.get("enable_evidence_termination") and state.get(
            "knowledge_retrieval_exhausted"
        ):
            updates = {
                "status": AgentStatus.INSUFFICIENT_EVIDENCE,
                "answer": "现有授权证据不足以回答该问题。",
                "citations": [],
                "business_sources": [],
                "knowledge_chunks": [],
                "business_evidence": [],
                "evidence_stats": _evidence_stats([], []),
            }
        else:
            updates = _fallback_response(state, deps)
    else:
        requested_facts = required_facts(state["question"], deps)
        required_business_tools = {
            str(fact.tool_name)
            for fact in requested_facts
            if fact.tool_name
            and fact.tool_name != ToolName.SEARCH_KNOWLEDGE.value
        }
        context = build_agentic_context(
            knowledge,
            business_evidence,
            max_chars=deps.rag_pipeline.settings.rag_max_context_chars,
            required_business_tools=required_business_tools,
        )
        if context.required_evidence_omitted:
            updates = {
                "status": AgentStatus.INSUFFICIENT_EVIDENCE,
                "answer": "必要业务证据超出上下文预算，无法形成可靠回答，请缩小查询范围后重试。",
                "citations": [],
                "business_sources": [],
                "knowledge_chunks": knowledge,
                "business_evidence": business_evidence,
                "evidence_stats": _evidence_stats(
                    knowledge, business_evidence, context=context
                ),
            }
        elif not context.text:
            updates = {
                "status": AgentStatus.INSUFFICIENT_EVIDENCE,
                "answer": "检索到的证据超出上下文预算，无法形成可靠回答。",
                "citations": [],
                "business_sources": [],
                "knowledge_chunks": knowledge,
                "business_evidence": business_evidence,
                "evidence_stats": _evidence_stats(
                    knowledge, business_evidence, context=context
                ),
            }
        else:
            try:
                planning_enabled = bool(
                    state.get(
                        "enable_planning_optimization",
                        deps.enable_planning_optimization,
                    )
                )
                optimization_enabled = planning_enabled or bool(
                    state.get(
                        "enable_context_resolution",
                        deps.enable_context_resolution,
                    )
                )
                if optimization_enabled:
                    answer_messages = build_planning_answer_messages(
                        state["question"],
                        deps.current_date,
                        context.text,
                        [item.description for item in requested_facts],
                    )
                else:
                    answer_messages = build_agentic_answer_messages(
                        state["question"],
                        deps.current_date,
                        context.text,
                    )
                check_request_control(control)
                emit_event(
                    deps.event_sink,
                    EventType.ANSWER_STARTED,
                    {"path": "agentic"},
                )
                response = call_with_request_control(
                    deps.llm_client.structured_chat,
                    answer_messages,
                    GroundedAnswer,
                    temperature=0.0,
                    request_control=control,
                )
                check_request_control(control)
            except RequestControlError:
                raise
            except Exception as error:  # noqa: BLE001
                updates = {
                    "status": AgentStatus.ERROR,
                    "answer": "答案生成失败，请稍后重试。",
                    "error": f"{type(error).__name__}: {str(error)[:200]}",
                    "citations": [],
                    "business_sources": [],
                    "knowledge_chunks": knowledge,
                    "business_evidence": business_evidence,
                    "evidence_stats": _evidence_stats(
                        knowledge, business_evidence, context=context
                    ),
                }
            else:
                token_usage = dict(state.get("token_usage", {}))
                token_usage_available = dict(
                    state.get("token_usage_available", {})
                )
                _record_llm_usage(
                    token_usage,
                    token_usage_available,
                    "agent_answer",
                    response.usage,
                )
                if not response.data.answerable:
                    updates = {
                        "status": AgentStatus.INSUFFICIENT_EVIDENCE,
                        "answer": _strip_inline_citations(response.data.answer),
                        "citations": [],
                        "business_sources": [],
                        "knowledge_chunks": knowledge,
                        "business_evidence": business_evidence,
                        "token_usage": token_usage,
                        "token_usage_available": token_usage_available,
                        "evidence_stats": _evidence_stats(
                            knowledge, business_evidence, context=context
                        ),
                    }
                else:
                    inline_labels = _inline_labels(response.data.answer)
                    citation_labels = list(
                        dict.fromkeys([*response.data.citations, *inline_labels])
                    )
                    resolution = resolve_agentic_citations(
                        citation_labels,
                        context,
                        deps.user_context.role,
                    )
                    unknown_business_ids = _business_ids(response.data.answer) - set(
                        context.business_ids
                    )
                    if resolution.invalid or unknown_business_ids or (
                        not resolution.citations
                        and not resolution.business_sources
                    ):
                        updates = {
                            "status": AgentStatus.ERROR,
                            "answer": "",
                            "error": "Agentic 回答引用校验失败",
                            "citations": [],
                            "business_sources": [],
                            "knowledge_chunks": knowledge,
                            "business_evidence": business_evidence,
                            "token_usage": token_usage,
                            "token_usage_available": token_usage_available,
                            "evidence_stats": _evidence_stats(
                                knowledge, business_evidence, context=context
                            ),
                        }
                    else:
                        resolved_labels = [
                            *[item.label for item in resolution.citations],
                            *[item.label for item in resolution.business_sources],
                        ]
                        answer = _ensure_inline_citations(
                            response.data.answer,
                            resolved_labels,
                        )
                        updates = {
                            "status": AgentStatus.SUCCESS,
                            "answer": answer,
                            "citations": resolution.citations,
                            "business_sources": resolution.business_sources,
                            "knowledge_chunks": knowledge,
                            "business_evidence": business_evidence,
                            "token_usage": token_usage,
                            "token_usage_available": token_usage_available,
                            "evidence_stats": _evidence_stats(
                                knowledge,
                                business_evidence,
                                context=context,
                                citations=resolution.citations,
                                business_sources=resolution.business_sources,
                            ),
                        }

    if "evidence_stats" not in updates:
        updates["evidence_stats"] = _evidence_stats(
            knowledge,
            business_evidence,
        )
    elapsed = 1000 * (time.perf_counter() - started)
    latencies = dict(state.get("latencies_ms", {}))
    latencies["respond_ms"] = round(latencies.get("respond_ms", 0.0) + elapsed, 3)
    updates["latencies_ms"] = latencies
    updates["execution_trace"] = _trace(
        state,
        node="respond",
        status=updates.get("status", AgentStatus.ERROR).value,
        elapsed_ms=round(elapsed, 3),
    )
    return updates


def _after_decide(state: AgenticState) -> str:
    return "execute_tools" if state.get("pending_tool_calls") else "respond"


def _after_execute(state: AgenticState) -> str:
    status = state.get("status")
    if status in TERMINAL_STATUSES:
        return "respond"
    # 知识检索耗尽只抑制后续知识检索；保留一次决策机会，允许必要的业务工具调用。
    return "decide"


def _runtime_deps(runtime: Runtime[AgenticRuntimeContext]) -> AgentDependencies:
    context = getattr(runtime, "context", None)
    if isinstance(context, AgenticRuntimeContext):
        return context.deps
    if isinstance(context, AgentDependencies):
        return context
    raise ValueError("Agentic Graph 缺少请求级 Runtime Context")


def _run_node_hook(
    runtime: Runtime[AgenticRuntimeContext],
    node_name: str,
    state: AgenticState,
) -> None:
    context = getattr(runtime, "context", None)
    deps = getattr(context, "deps", None)
    control = getattr(deps, "request_control", None)
    check_request_control(control)
    hook = getattr(context, "node_hook", None)
    if callable(hook):
        hook(node_name, state)
    check_request_control(control)


def _node_with_events(
    node_name: str,
    state: AgenticState,
    runtime: Runtime[AgenticRuntimeContext],
    node_func: Callable[[AgenticState, AgentDependencies], AgenticState],
) -> AgenticState:
    deps = _runtime_deps(runtime)
    sink = deps.event_sink
    started = time.perf_counter()
    emit_event(sink, EventType.NODE_STARTED, {"node": node_name})
    try:
        _run_node_hook(runtime, node_name, state)
        result = node_func(state, deps)
    except RequestControlError as error:
        emit_event(
            sink,
            EventType.NODE_FINISHED,
            {
                "node": node_name,
                "status": error.code,
                "elapsed_ms": round(1000 * (time.perf_counter() - started), 3),
                "error_category": error.code,
            },
        )
        raise
    except Exception as error:
        emit_event(
            sink,
            EventType.NODE_FINISHED,
            {
                "node": node_name,
                "status": "error",
                "elapsed_ms": round(1000 * (time.perf_counter() - started), 3),
                "error_category": type(error).__name__,
            },
        )
        raise
    status = result.get("status") if isinstance(result, dict) else None
    status_text = (
        getattr(status, "value", str(status)) if status is not None else "completed"
    )
    emit_event(
        sink,
        EventType.NODE_FINISHED,
        {
            "node": node_name,
            "status": status_text,
            "elapsed_ms": round(1000 * (time.perf_counter() - started), 3),
        },
    )
    return result


def _decide_with_runtime(
    state: AgenticState,
    runtime: Runtime[AgenticRuntimeContext],
) -> AgenticState:
    return _node_with_events("decide", state, runtime, _decide_node)


def _execute_tools_with_runtime(
    state: AgenticState,
    runtime: Runtime[AgenticRuntimeContext],
) -> AgenticState:
    return _node_with_events("execute_tools", state, runtime, _execute_tools_node)


def _respond_with_runtime(
    state: AgenticState,
    runtime: Runtime[AgenticRuntimeContext],
) -> AgenticState:
    return _node_with_events("respond", state, runtime, _respond_node)


def build_agentic_graph(
    *,
    checkpointer: BaseCheckpointSaver | None = None,
):
    graph = StateGraph(AgenticState, context_schema=AgenticRuntimeContext)
    graph.add_node("decide", _decide_with_runtime)
    graph.add_node("execute_tools", _execute_tools_with_runtime)
    graph.add_node("respond", _respond_with_runtime)
    graph.set_entry_point("decide")
    graph.add_conditional_edges(
        "decide",
        _after_decide,
        {"execute_tools": "execute_tools", "respond": "respond"},
    )
    graph.add_conditional_edges(
        "execute_tools",
        _after_execute,
        {"decide": "decide", "respond": "respond"},
    )
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer)


def _initial_agentic_state(
    question: str,
    deps: AgentDependencies,
    *,
    history: list[ChatMessage] | None = None,
    prior_business_evidence: list[dict[str, Any]] | None = None,
    require_confirmation: bool = False,
) -> AgenticState:
    initial_business = [
        {**evidence, "from_history": True}
        for evidence in (prior_business_evidence or [])
        if evidence.get("status") == AgentStatus.SUCCESS.value
    ]
    return {
        "question": question.strip(),
        "messages": _initial_messages(
            question,
            history,
            deps.current_date,
            initial_business,
            enable_planning_optimization=deps.enable_planning_optimization,
        ),
        "pending_tool_calls": [],
        "observations": [],
        "knowledge_evidence": [],
        "business_evidence": initial_business,
        "iteration_count": 0,
        "tool_call_count": 0,
        "executed_tool_call_count": 0,
        "skipped_tool_call_count": 0,
        "duplicate_tool_call_count": 0,
        "retrieval_count": 0,
        "requested_retrieval_count": 0,
        "seen_tool_calls": [],
        "enable_evidence_termination": deps.enable_evidence_termination,
        "enable_planning_optimization": deps.enable_planning_optimization,
        "enable_context_resolution": deps.enable_context_resolution,
        "require_confirmation": bool(require_confirmation),
        "confirmation_status": None,
        "resolved_query": None,
        "inherited_conditions": {},
        "updated_conditions": {},
        "context_resolution_status": None,
        "context_conditions": {},
        "tool_call_purposes": [],
        "planning_termination_reason": None,
        "knowledge_retrieval_exhausted": False,
        "termination_reason": None,
        "evidence_gain": {},
        "repeated_retrieval_count": 0,
        "no_progress_count": 0,
        "early_termination_triggered": False,
        "business_fact_keys": [],
        "business_new_fact_count": 0,
        "business_duplicate_fact_count": 0,
        "business_failed_query_count": 0,
        "scheduled_tool_call_count": 0,
        "scheduled_retrieval_count": 0,
        "last_batch_had_business_tool": False,
        "answer": "",
        "citations": [],
        "business_sources": [],
        "status": None,
        "error": None,
        "execution_trace": [],
        "token_usage": {},
        "token_usage_available": {},
        "evidence_stats": {},
        "latencies_ms": {},
    }


def build_agentic_result(
    final: dict[str, Any],
    question: str,
    deps: AgentDependencies,
) -> AgentResult:
    """将 AgenticState 最终值转换为脱敏 AgentResult。"""

    status = final.get("status") or AgentStatus.ERROR
    intent = AgentIntent.AGENTIC
    knowledge = final.get("knowledge_evidence", [])
    business_evidence = final.get("business_evidence", [])
    current_business = [
        evidence
        for evidence in business_evidence
        if not evidence.get("from_history")
    ]
    tool_result = (
        current_business[-1].get("result")
        if current_business
        else None
    )
    if status == AgentStatus.ERROR and not final.get("answer"):
        final["answer"] = "Agent 执行失败，请稍后重试。"
    latencies = dict(final.get("latencies_ms", {}))
    latencies["total_ms"] = round(
        latencies.get("decide_ms", 0.0)
        + latencies.get("execute_ms", 0.0)
        + latencies.get("respond_ms", 0.0),
        3,
    )
    requested_tool_calls = final.get("tool_call_count", 0)
    enabled = bool(final.get("enable_evidence_termination", False))
    termination_reason = final.get("termination_reason") if enabled else None
    if enabled and termination_reason is None:
        if status == AgentStatus.BUDGET_EXHAUSTED:
            termination_reason = "budget_exhausted"
        elif status == AgentStatus.ERROR:
            termination_reason = "error"
        elif status == AgentStatus.PERMISSION_DENIED:
            termination_reason = "permission_denied"
        elif status == AgentStatus.NOT_FOUND:
            termination_reason = "not_found"
        elif status == AgentStatus.UNSUPPORTED:
            termination_reason = "unsupported"
        elif status == AgentStatus.CANCELLED:
            termination_reason = "cancelled"
        elif status == AgentStatus.DEADLINE_EXCEEDED:
            termination_reason = "deadline_exceeded"
        elif status == AgentStatus.CLARIFICATION_REQUIRED:
            termination_reason = "clarification_required"
        elif knowledge or any(
            item.get("status") == AgentStatus.SUCCESS.value
            for item in current_business
        ):
            termination_reason = "evidence_sufficient"
        else:
            termination_reason = "model_finished"
    planning_enabled = bool(
        final.get("enable_planning_optimization", deps.enable_planning_optimization)
    )
    planning_termination_reason: str | None = None
    if planning_enabled:
        status_to_planning_reason = {
            AgentStatus.BUDGET_EXHAUSTED: "budget_exhausted",
            AgentStatus.ERROR: "error",
            AgentStatus.PERMISSION_DENIED: "permission_denied",
            AgentStatus.NOT_FOUND: "not_found",
            AgentStatus.UNSUPPORTED: "unsupported",
            AgentStatus.CANCELLED: "cancelled",
            AgentStatus.DEADLINE_EXCEEDED: "deadline_exceeded",
            AgentStatus.CLARIFICATION_REQUIRED: "clarification_required",
            AgentStatus.INSUFFICIENT_EVIDENCE: "insufficient_evidence",
        }
        planning_termination_reason = status_to_planning_reason.get(status)
        if planning_termination_reason is None:
            missing = missing_required_facts(question, final, deps)
            planning_termination_reason = (
                "missing_required_facts"
                if missing
                else "required_facts_satisfied"
            )
        if termination_reason is None:
            termination_reason = planning_termination_reason
    tool_call_purposes: list[dict[str, Any]] = []
    for observation in final.get("observations", []):
        if not isinstance(observation, dict) or not observation.get("tool_name"):
            continue
        tool_name = str(observation["tool_name"])
        tool_call_purposes.append(
            {
                "tool_name": tool_name,
                "purpose": tool_purpose(tool_name, question),
                "status": observation.get("status"),
            }
        )
    trace = final.get("execution_trace", [])
    evidence_gain = _build_evidence_gain(
        trace,
        repeated_retrieval_count=final.get("repeated_retrieval_count", 0),
        no_progress_count=final.get("no_progress_count", 0),
        business_new_fact_count=final.get("business_new_fact_count", 0),
        business_duplicate_fact_count=final.get(
            "business_duplicate_fact_count", 0
        ),
        business_failed_query_count=final.get("business_failed_query_count", 0),
        requested_retrieval_count=final.get("requested_retrieval_count", 0),
        retrieval_count=final.get("retrieval_count", 0),
    )
    return AgentResult(
        status=status,
        question=question.strip(),
        intent=intent,
        answer=final.get("answer", ""),
        citations=final.get("citations", []),
        tool_result=tool_result,
        rag_result=None,
        routing_mode="native_function_calling",
        token_usage=final.get("token_usage", {}),
        token_usage_available=final.get("token_usage_available", {}),
        latencies_ms=latencies,
        execution_trace=trace,
        business_sources=final.get("business_sources", []),
        knowledge_chunks=knowledge,
        business_evidence=business_evidence,
        evidence_stats=final.get("evidence_stats", {}),
        iterations=final.get("iteration_count", 0),
        tool_call_count=requested_tool_calls,
        requested_tool_call_count=requested_tool_calls,
        executed_tool_call_count=final.get("executed_tool_call_count", 0),
        skipped_tool_call_count=final.get("skipped_tool_call_count", 0),
        duplicate_tool_call_count=final.get("duplicate_tool_call_count", 0),
        retrieval_count=final.get("retrieval_count", 0),
        requested_retrieval_count=final.get("requested_retrieval_count", 0),
        termination_reason=termination_reason,
        evidence_gain=evidence_gain,
        repeated_retrieval_count=final.get("repeated_retrieval_count", 0),
        no_progress_count=final.get("no_progress_count", 0),
        early_termination_triggered=bool(
            final.get("early_termination_triggered", False)
        ),
        planning_optimization_enabled=planning_enabled,
        context_resolution_enabled=bool(
            final.get("enable_context_resolution", deps.enable_context_resolution)
        ),
        tool_call_purposes=tool_call_purposes,
        planning_termination_reason=planning_termination_reason,
        error=final.get("error"),
    )


def run_agentic(
    question: str,
    deps: AgentDependencies,
    *,
    history: list[ChatMessage] | None = None,
    prior_business_evidence: list[dict[str, Any]] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    thread_id: str | None = None,
    require_confirmation: bool = False,
    node_hook: Callable[[str, AgenticState], None] | None = None,
    request_control: RequestControl | None = None,
    event_sink: EventSink | None = None,
) -> AgentResult:
    if request_control is not None:
        deps = replace(deps, request_control=request_control)
    if event_sink is not None:
        deps = replace(deps, event_sink=event_sink)
    sink = deps.event_sink
    emit_started(sink, path="agentic")
    try:
        check_request_control(deps.request_control)
        if not question.strip():
            raise ValueError("问题不能为空")
        if checkpointer is not None and not thread_id:
            raise ValueError("使用 checkpointer 时必须提供 thread_id")
        state = _initial_agentic_state(
            question,
            deps,
            history=history,
            prior_business_evidence=prior_business_evidence,
            require_confirmation=require_confirmation,
        )
        compiled = build_agentic_graph(checkpointer=checkpointer)
        config = (
            {"configurable": {"thread_id": thread_id}}
            if thread_id is not None
            else None
        )
        final = compiled.invoke(
            state,
            config=config,
            context=AgenticRuntimeContext(deps=deps, node_hook=node_hook),
        )
        check_request_control(deps.request_control)
    except RequestControlError as error:
        emit_control_terminal(sink, error)
        raise
    except Exception:
        emit_error_terminal(sink, category="agentic_execution_error")
        raise
    interrupts = final.get("__interrupt__")
    if interrupts:
        payload = getattr(interrupts[0], "value", None)
        raise AgentExecutionInterrupted(payload)
    return build_agentic_result(final, question, deps)
