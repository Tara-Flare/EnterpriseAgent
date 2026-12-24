"""LangGraph 单轮 Agent 节点实现。"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from pydantic import BaseModel, ValidationError

from enterpriseagent.agent.planning import explicit_list_limit
from enterpriseagent.agent.prompt import build_fallback_messages, build_route_messages
from enterpriseagent.agent.state import AgentState
from enterpriseagent.db.client import DatabaseError, MySQLClient
from enterpriseagent.events import EventSink, EventType, emit_event
from enterpriseagent.llm import LLMClient
from enterpriseagent.rag.pipeline import NaiveRAGPipeline
from enterpriseagent.rag.schemas import CitationRef, RAGResult
from enterpriseagent.request_control import (
    RequestControl,
    RequestControlError,
    call_with_request_control,
    check_request_control,
)
from enterpriseagent.schemas.agent import (
    AgentIntent,
    AgentStatus,
    ApprovalStatusArgs,
    EmployeeProfileArgs,
    ExpenseClaimsArgs,
    FallbackDecision,
    LeaveBalanceArgs,
    LeaveRecordsArgs,
    SearchKnowledgeArgs,
    ToolName,
)
from enterpriseagent.tools.business import (
    BusinessPermissionError,
    BusinessRecordNotFound,
    UserContext,
    get_approval_status,
    get_employee_profile,
    get_expense_claims,
    get_leave_balance,
    get_leave_records,
)

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": (
                "查询企业制度、政策、流程、金额标准等知识库内容。"
                "query 可为重写后的检索问题；省略时使用当前用户问题。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "可选的检索 query，例如补充城市、职级后的查询。",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_employee_profile",
            "description": "查询员工个人信息。查询本人时不要传 employee_id。",
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_id": {
                        "type": "string",
                        "description": "目标员工编号，例如 E0002；本人查询留空。",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_leave_balance",
            "description": "查询员工年假余额。查询本人时不要传 employee_id。",
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_id": {"type": "string"},
                    "year": {"type": "integer"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_leave_records",
            "description": "查询员工请假记录。查询本人时不要传 employee_id。",
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_id": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": ["approved", "pending", "rejected"],
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_expense_claims",
            "description": (
                "查询员工报销记录，可按状态和类别过滤。查询本人时不要传 employee_id。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_id": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": ["approved", "pending", "rejected"],
                    },
                    "category": {
                        "type": "string",
                        "enum": ["travel", "office", "meals", "training", "other"],
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_approval_status",
            "description": "查询某条报销的审批状态，必须提供 expense_id。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expense_id": {
                        "type": "string",
                        "description": "报销编号，例如 EXP-0047。",
                    }
                },
                "required": ["expense_id"],
                "additionalProperties": False,
            },
        },
    },
]

BUSINESS_ARG_MODELS: dict[ToolName, type[BaseModel]] = {
    ToolName.GET_EMPLOYEE_PROFILE: EmployeeProfileArgs,
    ToolName.GET_LEAVE_BALANCE: LeaveBalanceArgs,
    ToolName.GET_LEAVE_RECORDS: LeaveRecordsArgs,
    ToolName.GET_EXPENSE_CLAIMS: ExpenseClaimsArgs,
    ToolName.GET_APPROVAL_STATUS: ApprovalStatusArgs,
}

_EXPLICIT_YEAR = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
_RELATIVE_YEARS = {
    "今年": 0,
    "本年": 0,
    "去年": -1,
    "上一年": -1,
    "前年": -2,
}


def resolve_year_from_question(
    question: str,
    current_date: date,
    fallback_year: int | None = None,
) -> tuple[int | None, list[int]]:
    """从问题中确定性提取年份；未指定时使用会话已确认年份或 None。"""

    candidates = {int(value) for value in _EXPLICIT_YEAR.findall(question)}
    for phrase, offset in _RELATIVE_YEARS.items():
        if phrase in question:
            candidates.add(current_date.year + offset)
    if len(candidates) > 1:
        return None, sorted(candidates)
    if candidates:
        return candidates.pop(), []
    return fallback_year, []


STATUS_LABELS = {
    "approved": "approved（已批准）",
    "pending": "pending（待审批）",
    "rejected": "rejected（已拒绝）",
}
LEAVE_TYPE_LABELS = {
    "annual": "年假",
    "sick": "病假",
    "personal": "事假",
}


@dataclass(frozen=True)
class AgentDependencies:
    llm_client: LLMClient
    rag_pipeline: NaiveRAGPipeline
    db_client: MySQLClient
    user_context: UserContext
    top_k: int = 5
    current_date: date = field(default_factory=date.today)
    default_year: int | None = None
    enable_evidence_termination: bool = False
    enable_planning_optimization: bool = False
    enable_context_resolution: bool = False
    request_control: RequestControl | None = None
    event_sink: EventSink | None = None


def _merge_usage(current: dict[str, int], extra: dict[str, int]) -> dict[str, int]:
    merged = dict(current)
    for key, value in extra.items():
        merged[key] = merged.get(key, 0) + value
    return merged


def _trace(
    state: AgentState,
    **entry: Any,
) -> list[dict[str, Any]]:
    return [*state.get("execution_trace", []), entry]


def _route_failure_state(
    state: AgentState,
    message: str,
    *,
    elapsed_ms: float,
    usage: dict[str, int],
    routing_mode: str,
) -> AgentState:
    return {
        "intent": AgentIntent.UNSUPPORTED,
        "status": AgentStatus.ERROR,
        "answer": message,
        "error": message,
        "routing_mode": routing_mode,
        "token_usage": _merge_usage(state.get("token_usage", {}), usage),
        "latencies_ms": {
            **state.get("latencies_ms", {}),
            "route_ms": round(elapsed_ms, 3),
        },
        "execution_trace": _trace(
            state,
            node="route",
            status=AgentStatus.ERROR.value,
            routing_mode=routing_mode,
            elapsed_ms=round(elapsed_ms, 3),
        ),
    }


def route_node(state: AgentState, deps: AgentDependencies) -> AgentState:
    started = time.perf_counter()
    question = state["question"]
    usage: dict[str, int] = {}
    control = deps.request_control
    check_request_control(control)
    try:
        native = call_with_request_control(
            deps.llm_client.chat_with_tools,
            build_route_messages(question, deps.current_date),
            TOOL_SPECS,
            temperature=0.0,
            request_control=control,
        )
        check_request_control(control)
        usage["route_native_total"] = native.usage.total_tokens
        tool_calls = native.tool_calls
        if len(tool_calls) > 1:
            elapsed = 1000 * (time.perf_counter() - started)
            return {
                "intent": AgentIntent.UNSUPPORTED,
                "status": AgentStatus.UNSUPPORTED,
                "answer": "当前阶段每次只支持一个工具调用，暂不支持多工具综合任务。",
                "routing_mode": "native_function_calling",
                "token_usage": _merge_usage(state.get("token_usage", {}), usage),
                "latencies_ms": {
                    **state.get("latencies_ms", {}),
                    "route_ms": round(elapsed, 3),
                },
                "execution_trace": _trace(
                    state,
                    node="route",
                    status="multiple_tool_calls",
                    routing_mode="native_function_calling",
                    tool_calls=len(tool_calls),
                    elapsed_ms=round(elapsed, 3),
                ),
            }
        if len(tool_calls) == 1:
            call = tool_calls[0]
            try:
                tool_name = ToolName(call.name)
            except ValueError:
                elapsed = 1000 * (time.perf_counter() - started)
                return {
                    "intent": AgentIntent.UNSUPPORTED,
                    "status": AgentStatus.UNSUPPORTED,
                    "tool_name": None,
                    "answer": "当前系统不支持该工具请求。",
                    "routing_mode": "native_function_calling",
                    "token_usage": _merge_usage(state.get("token_usage", {}), usage),
                    "latencies_ms": {
                        **state.get("latencies_ms", {}),
                        "route_ms": round(elapsed, 3),
                    },
                    "execution_trace": _trace(
                        state,
                        node="route",
                        status="unknown_tool",
                        tool_name=call.name,
                        routing_mode="native_function_calling",
                        elapsed_ms=round(elapsed, 3),
                    ),
                }

            if tool_name == ToolName.SEARCH_KNOWLEDGE:
                try:
                    knowledge_args = SearchKnowledgeArgs.model_validate(
                        call.arguments
                    )
                except ValidationError:
                    elapsed = 1000 * (time.perf_counter() - started)
                    return {
                        "intent": AgentIntent.CLARIFICATION,
                        "status": AgentStatus.CLARIFICATION_REQUIRED,
                        "tool_name": tool_name,
                        "tool_arguments": dict(call.arguments),
                        "answer": "检索参数格式不正确，请重新描述要查询的制度问题。",
                        "routing_mode": "native_function_calling",
                        "token_usage": _merge_usage(
                            state.get("token_usage", {}), usage
                        ),
                        "latencies_ms": {
                            **state.get("latencies_ms", {}),
                            "route_ms": round(elapsed, 3),
                        },
                        "execution_trace": _trace(
                            state,
                            node="route",
                            status="invalid_tool_arguments",
                            tool_name=tool_name.value,
                            arguments=dict(call.arguments),
                            routing_mode="native_function_calling",
                            elapsed_ms=round(elapsed, 3),
                        ),
                    }
                elapsed = 1000 * (time.perf_counter() - started)
                tool_arguments = knowledge_args.model_dump(
                    mode="json", exclude_none=True
                )
                return {
                    "intent": AgentIntent.KNOWLEDGE,
                    "status": None,
                    "tool_name": tool_name,
                    "tool_arguments": tool_arguments,
                    "routing_mode": "native_function_calling",
                    "token_usage": _merge_usage(state.get("token_usage", {}), usage),
                    "latencies_ms": {
                        **state.get("latencies_ms", {}),
                        "route_ms": round(elapsed, 3),
                    },
                    "execution_trace": _trace(
                        state,
                        node="route",
                        status="selected_tool",
                        intent=AgentIntent.KNOWLEDGE.value,
                        tool_name=tool_name.value,
                        arguments=tool_arguments,
                        routing_mode="native_function_calling",
                        elapsed_ms=round(elapsed, 3),
                    ),
                }

            model = BUSINESS_ARG_MODELS.get(tool_name)
            if model is None:
                elapsed = 1000 * (time.perf_counter() - started)
                return {
                    "intent": AgentIntent.UNSUPPORTED,
                    "status": AgentStatus.UNSUPPORTED,
                    "tool_name": tool_name,
                    "answer": "当前系统不支持该业务工具。",
                    "routing_mode": "native_function_calling",
                    "token_usage": _merge_usage(state.get("token_usage", {}), usage),
                    "latencies_ms": {
                        **state.get("latencies_ms", {}),
                        "route_ms": round(elapsed, 3),
                    },
                    "execution_trace": _trace(
                        state,
                        node="route",
                        status="unsupported_tool",
                        tool_name=tool_name.value,
                        routing_mode="native_function_calling",
                        elapsed_ms=round(elapsed, 3),
                    ),
                }
            validated_args = dict(call.arguments)
            if tool_name in {
                ToolName.GET_EXPENSE_CLAIMS,
                ToolName.GET_LEAVE_RECORDS,
            }:
                explicit_limit = explicit_list_limit(question)
                if explicit_limit is not None:
                    validated_args["limit"] = explicit_limit
            try:
                validated = model.model_validate(validated_args)
            except ValidationError:
                elapsed = 1000 * (time.perf_counter() - started)
                if tool_name == ToolName.GET_APPROVAL_STATUS:
                    answer = "请提供需要查询的报销编号，例如 EXP-0047。"
                else:
                    answer = "请求参数不完整或格式不正确，请补充有效的员工编号后重试。"
                return {
                    "intent": AgentIntent.CLARIFICATION,
                    "status": AgentStatus.CLARIFICATION_REQUIRED,
                    "tool_name": tool_name,
                    "tool_arguments": dict(call.arguments),
                    "answer": answer,
                    "routing_mode": "native_function_calling",
                    "token_usage": _merge_usage(state.get("token_usage", {}), usage),
                    "latencies_ms": {
                        **state.get("latencies_ms", {}),
                        "route_ms": round(elapsed, 3),
                    },
                    "execution_trace": _trace(
                        state,
                        node="route",
                        status="invalid_tool_arguments",
                        tool_name=tool_name.value,
                        arguments=dict(call.arguments),
                        routing_mode="native_function_calling",
                        elapsed_ms=round(elapsed, 3),
                    ),
                }

            if tool_name == ToolName.GET_LEAVE_BALANCE:
                requested_year, ambiguous = resolve_year_from_question(
                    question,
                    deps.current_date,
                    deps.default_year,
                )
                if ambiguous:
                    elapsed = 1000 * (time.perf_counter() - started)
                    return {
                        "intent": AgentIntent.CLARIFICATION,
                        "status": AgentStatus.CLARIFICATION_REQUIRED,
                        "tool_name": tool_name,
                        "tool_arguments": dict(call.arguments),
                        "answer": "请明确要查询哪一年的年假余额，例如 2026 年。",
                        "routing_mode": "native_function_calling",
                        "token_usage": _merge_usage(state.get("token_usage", {}), usage),
                        "latencies_ms": {
                            **state.get("latencies_ms", {}),
                            "route_ms": round(elapsed, 3),
                        },
                        "execution_trace": _trace(
                            state,
                            node="route",
                            status="ambiguous_year",
                            tool_name=tool_name.value,
                            year_candidates=ambiguous,
                            routing_mode="native_function_calling",
                            elapsed_ms=round(elapsed, 3),
                        ),
                    }
                validated = validated.model_copy(update={"year": requested_year})

            tool_arguments = validated.model_dump(mode="json", exclude_none=True)
            elapsed = 1000 * (time.perf_counter() - started)
            return {
                "intent": AgentIntent.BUSINESS,
                "status": None,
                "tool_name": tool_name,
                "tool_arguments": tool_arguments,
                "routing_mode": "native_function_calling",
                "token_usage": _merge_usage(state.get("token_usage", {}), usage),
                "latencies_ms": {
                    **state.get("latencies_ms", {}),
                    "route_ms": round(elapsed, 3),
                },
                "execution_trace": _trace(
                    state,
                    node="route",
                    status="selected_tool",
                    intent=AgentIntent.BUSINESS.value,
                    tool_name=tool_name.value,
                    arguments=tool_arguments,
                    routing_mode="native_function_calling",
                    elapsed_ms=round(elapsed, 3),
                ),
            }

        # 没有工具调用时，使用结构化输出区分 direct / clarification / unsupported。
        check_request_control(control)
        fallback = call_with_request_control(
            deps.llm_client.structured_chat,
            build_fallback_messages(
                question,
                native.content,
                deps.current_date,
            ),
            FallbackDecision,
            temperature=0.0,
            request_control=control,
        )
        check_request_control(control)
        usage["route_fallback_total"] = fallback.usage.total_tokens
        intent = AgentIntent(fallback.data.intent)
        status = {
            AgentIntent.DIRECT: AgentStatus.SUCCESS,
            AgentIntent.CLARIFICATION: AgentStatus.CLARIFICATION_REQUIRED,
            AgentIntent.UNSUPPORTED: AgentStatus.UNSUPPORTED,
        }[intent]
        elapsed = 1000 * (time.perf_counter() - started)
        return {
            "intent": intent,
            "status": status,
            "answer": fallback.data.message,
            "routing_mode": "structured_fallback",
            "token_usage": _merge_usage(state.get("token_usage", {}), usage),
            "latencies_ms": {
                **state.get("latencies_ms", {}),
                "route_ms": round(elapsed, 3),
            },
            "execution_trace": _trace(
                state,
                node="route",
                status="no_tool_call",
                intent=intent.value,
                routing_mode="structured_fallback",
                elapsed_ms=round(elapsed, 3),
            ),
        }
    except RequestControlError:
        raise
    except Exception as error:  # noqa: BLE001 - 路由失败必须显式返回
        elapsed = 1000 * (time.perf_counter() - started)
        return _route_failure_state(
            state,
            f"意图识别失败：{type(error).__name__}: {str(error)[:200]}",
            elapsed_ms=elapsed,
            usage=usage,
            routing_mode="none",
        )


def route_selector(state: AgentState) -> str:
    intent = state.get("intent")
    if intent == AgentIntent.KNOWLEDGE:
        return "knowledge"
    if intent == AgentIntent.BUSINESS:
        return "business"
    return "respond"


def knowledge_node(state: AgentState, deps: AgentDependencies) -> AgentState:
    started = time.perf_counter()
    control = deps.request_control
    sink = deps.event_sink
    check_request_control(control)
    emit_event(
        sink,
        EventType.TOOL_STARTED,
        {"tool_name": ToolName.SEARCH_KNOWLEDGE.value},
    )
    try:
        query = state.get("tool_arguments", {}).get("query") or state["question"]
        result: RAGResult = call_with_request_control(
            deps.rag_pipeline.answer,
            query,
            deps.user_context.role,
            top_k=deps.top_k,
            mode="advanced",
            request_control=control,
            event_sink=sink,
        )
        check_request_control(control)
    except RequestControlError as error:
        emit_event(
            sink,
            EventType.TOOL_FINISHED,
            {
                "tool_name": ToolName.SEARCH_KNOWLEDGE.value,
                "status": error.code,
                "elapsed_ms": round(1000 * (time.perf_counter() - started), 3),
                "error_category": error.code,
            },
        )
        raise
    except Exception as error:  # noqa: BLE001 - RAG 系统异常必须显式返回
        elapsed = 1000 * (time.perf_counter() - started)
        emit_event(
            sink,
            EventType.TOOL_FINISHED,
            {
                "tool_name": ToolName.SEARCH_KNOWLEDGE.value,
                "status": "error",
                "elapsed_ms": round(elapsed, 3),
                "error_category": type(error).__name__,
            },
        )
        message = f"知识检索失败：{type(error).__name__}: {str(error)[:200]}"
        return {
            "status": AgentStatus.ERROR,
            "answer": "知识检索失败，请稍后重试。",
            "error": message,
            "latencies_ms": {
                **state.get("latencies_ms", {}),
                "knowledge_ms": round(elapsed, 3),
            },
            "execution_trace": _trace(
                state,
                node="knowledge",
                status=AgentStatus.ERROR.value,
                elapsed_ms=round(elapsed, 3),
            ),
        }
    emit_event(
        sink,
        EventType.TOOL_FINISHED,
        {
            "tool_name": ToolName.SEARCH_KNOWLEDGE.value,
            "status": result.status,
            "elapsed_ms": round(1000 * (time.perf_counter() - started), 3),
        },
    )
    status = {
        "success": AgentStatus.SUCCESS,
        "insufficient_evidence": AgentStatus.INSUFFICIENT_EVIDENCE,
        "error": AgentStatus.ERROR,
    }[result.status]
    elapsed = 1000 * (time.perf_counter() - started)
    usage = dict(result.token_usage)
    details = result.retrieval_details or {}
    return {
        "rag_result": result,
        "citations": result.citations,
        "status": status,
        "error": result.error,
        "token_usage": _merge_usage(state.get("token_usage", {}), usage),
        "latencies_ms": {
            **state.get("latencies_ms", {}),
            "knowledge_ms": round(elapsed, 3),
            "rag_total_ms": result.latencies_ms.get("total_ms", 0.0),
        },
        "execution_trace": _trace(
            state,
            node="knowledge",
            status=result.status,
            citations=len(result.citations),
            rerank_status=details.get("rerank_status"),
            elapsed_ms=round(elapsed, 3),
        ),
    }


def _execute_business_tool(
    deps: AgentDependencies,
    tool_name: ToolName,
    args: dict[str, Any],
) -> Any:
    client = deps.db_client
    user = deps.user_context
    control = deps.request_control
    check_request_control(control)
    control_kwargs = {"request_control": control} if control is not None else {}
    if tool_name == ToolName.GET_EMPLOYEE_PROFILE:
        result = get_employee_profile(
            client,
            user,
            args.get("employee_id"),
            **control_kwargs,
        )
    elif tool_name == ToolName.GET_LEAVE_BALANCE:
        result = get_leave_balance(
            client,
            user,
            args.get("employee_id"),
            year=args.get("year"),
            **control_kwargs,
        )
    elif tool_name == ToolName.GET_LEAVE_RECORDS:
        result = get_leave_records(
            client,
            user,
            args.get("employee_id"),
            status=args.get("status"),
            limit=args.get("limit", 20),
            **control_kwargs,
        )
    elif tool_name == ToolName.GET_EXPENSE_CLAIMS:
        result = get_expense_claims(
            client,
            user,
            args.get("employee_id"),
            status=args.get("status"),
            category=args.get("category"),
            limit=args.get("limit", 20),
            **control_kwargs,
        )
    elif tool_name == ToolName.GET_APPROVAL_STATUS:
        result = get_approval_status(
            client,
            user,
            args["expense_id"],
            **control_kwargs,
        )
    else:
        raise ValueError(f"不支持的业务工具：{tool_name}")
    check_request_control(control)
    return result


def business_node(state: AgentState, deps: AgentDependencies) -> AgentState:
    started = time.perf_counter()
    control = deps.request_control
    check_request_control(control)
    tool_name = state.get("tool_name")
    if tool_name is None:
        return {
            "status": AgentStatus.ERROR,
            "error": "业务工具缺失",
            "execution_trace": _trace(
                state, node="business", status=AgentStatus.ERROR.value
            ),
        }
    args = state.get("tool_arguments", {})
    sink = deps.event_sink
    emit_event(sink, EventType.TOOL_STARTED, {"tool_name": tool_name.value})
    try:
        result = _execute_business_tool(deps, tool_name, args)
        check_request_control(control)
        status = AgentStatus.SUCCESS
        error = None
    except RequestControlError as exc:
        emit_event(
            sink,
            EventType.TOOL_FINISHED,
            {
                "tool_name": tool_name.value,
                "status": exc.code,
                "elapsed_ms": round(1000 * (time.perf_counter() - started), 3),
                "error_category": exc.code,
            },
        )
        raise
    except BusinessPermissionError as exc:
        result = None
        status = AgentStatus.PERMISSION_DENIED
        error = str(exc)
    except BusinessRecordNotFound as exc:
        result = None
        status = AgentStatus.NOT_FOUND
        error = str(exc)
    except DatabaseError as exc:
        result = None
        status = AgentStatus.ERROR
        error = str(exc)
    except (ValueError, KeyError) as exc:
        result = None
        status = AgentStatus.CLARIFICATION_REQUIRED
        error = str(exc)
    except Exception as exc:
        emit_event(
            sink,
            EventType.TOOL_FINISHED,
            {
                "tool_name": tool_name.value,
                "status": "error",
                "elapsed_ms": round(1000 * (time.perf_counter() - started), 3),
                "error_category": type(exc).__name__,
            },
        )
        raise
    elapsed = 1000 * (time.perf_counter() - started)
    emit_event(
        sink,
        EventType.TOOL_FINISHED,
        {
            "tool_name": tool_name.value,
            "status": status.value,
            "elapsed_ms": round(elapsed, 3),
            **({"error_category": status.value} if error else {}),
        },
    )
    return {
        "tool_result": result,
        "status": status,
        "error": error,
        "latencies_ms": {
            **state.get("latencies_ms", {}),
            "business_ms": round(elapsed, 3),
        },
        "execution_trace": _trace(
            state,
            node="business",
            tool_name=tool_name.value,
            arguments=args,
            status=status.value,
            elapsed_ms=round(elapsed, 3),
        ),
    }


def _status_label(value: str) -> str:
    return STATUS_LABELS.get(value, value)


def _format_business_result(tool_name: ToolName, result: Any) -> str:
    if tool_name == ToolName.GET_EMPLOYEE_PROFILE:
        return (
            f"员工 {result['employee_id']}：{result['full_name']}，"
            f"部门 {result['department']}，职级 {result['job_level']}，"
            f"角色 {result['role']}，直属主管 {result.get('manager_id') or '无'}，"
            f"入职日期 {result['hire_date']}。"
        )
    if tool_name == ToolName.GET_LEAVE_BALANCE:
        return (
            f"员工 {result['employee_id']} {result['year']} 年年假总额度 "
            f"{result['total_days']} 天，已使用 {result['used_days']} 天，"
            f"剩余 {result['remaining_days']} 天。"
        )
    if tool_name == ToolName.GET_LEAVE_RECORDS:
        if not result:
            return "未查询到符合条件的请假记录。"
        lines = [f"共查询到 {len(result)} 条请假记录："]
        for row in result:
            lines.append(
                f"- {row['leave_id']}：{LEAVE_TYPE_LABELS.get(row['leave_type'], row['leave_type'])}，"
                f"{row['start_date']} 至 {row['end_date']}，{row['days']} 天，"
                f"{_status_label(row['status'])}。"
            )
        return "\n".join(lines)
    if tool_name == ToolName.GET_EXPENSE_CLAIMS:
        if not result:
            return "未查询到符合条件的报销记录。"
        lines = [f"共查询到 {len(result)} 条报销记录："]
        for row in result:
            lines.append(
                f"- {row['expense_id']}：{row['amount_cny']} 元，"
                f"{_status_label(row['status'])}，费用日期 {row['expense_date']}，"
                f"批准金额 {row['approved_amount_cny']} 元，{row['description']}。"
            )
        return "\n".join(lines)
    if tool_name == ToolName.GET_APPROVAL_STATUS:
        decision = result.get("decision_date") or "未决定"
        return (
            f"报销 {result['expense_id']} 的审批记录 {result['approval_id']}："
            f"{_status_label(result['status'])}，审批人 {result['approver_id']}，"
            f"审批日期 {decision}，报销金额 {result['amount_cny']} 元，"
            f"批准金额 {result['approved_amount_cny']} 元，意见：{result['comment']}。"
        )
    return "业务查询完成。"


def respond_node(state: AgentState, deps: AgentDependencies) -> AgentState:
    started = time.perf_counter()
    check_request_control(deps.request_control)
    intent = state.get("intent")
    status = state.get("status")
    answer = state.get("answer", "")
    citations: list[CitationRef] = state.get("citations", [])
    error = state.get("error")

    if intent == AgentIntent.KNOWLEDGE:
        rag_result = state.get("rag_result")
        if rag_result is None:
            status = AgentStatus.ERROR
            error = "知识检索结果缺失"
            answer = "知识检索失败，请稍后重试。"
        else:
            answer = rag_result.answer or answer
            citations = rag_result.citations
            status = {
                "success": AgentStatus.SUCCESS,
                "insufficient_evidence": AgentStatus.INSUFFICIENT_EVIDENCE,
                "error": AgentStatus.ERROR,
            }[rag_result.status]
            error = rag_result.error
            if not answer and status == AgentStatus.SUCCESS:
                status = AgentStatus.ERROR
                error = "知识问答返回空答案"
                answer = "知识问答失败，请稍后重试。"
    elif intent == AgentIntent.BUSINESS:
        if status == AgentStatus.SUCCESS:
            answer = _format_business_result(state["tool_name"], state.get("tool_result"))
        elif status == AgentStatus.PERMISSION_DENIED:
            answer = "当前身份无权访问该业务数据。"
        elif status == AgentStatus.NOT_FOUND:
            answer = error or "未找到对应业务记录。"
        elif status == AgentStatus.CLARIFICATION_REQUIRED:
            answer = answer or "请补充必要的查询参数后重试。"
        else:
            status = AgentStatus.ERROR
            answer = "业务查询失败，请稍后重试。"
    elif intent in {
        AgentIntent.DIRECT,
        AgentIntent.CLARIFICATION,
        AgentIntent.UNSUPPORTED,
    }:
        answer = answer or "暂时无法处理该请求。"
        if status is None:
            status = (
                AgentStatus.SUCCESS
                if intent == AgentIntent.DIRECT
                else AgentStatus.CLARIFICATION_REQUIRED
                if intent == AgentIntent.CLARIFICATION
                else AgentStatus.UNSUPPORTED
            )
    else:
        status = AgentStatus.ERROR
        answer = "Agent 路由失败，请稍后重试。"
        error = error or "unknown_intent"

    if status is None:
        status = AgentStatus.ERROR
        answer = answer or "Agent 处理失败，请稍后重试。"
        error = error or "unknown_status"

    elapsed = 1000 * (time.perf_counter() - started)
    latencies = dict(state.get("latencies_ms", {}))
    latencies["respond_ms"] = round(elapsed, 3)
    latencies["total_ms"] = round(sum(
        latencies.get(key, 0.0)
        for key in ("route_ms", "knowledge_ms", "business_ms", "respond_ms")
    ), 3)
    return {
        "answer": answer,
        "citations": citations,
        "status": status,
        "error": error,
        "latencies_ms": latencies,
        "execution_trace": _trace(
            state,
            node="respond",
            status=status.value,
            elapsed_ms=round(elapsed, 3),
        ),
    }
