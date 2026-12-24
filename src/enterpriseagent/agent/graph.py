"""LangGraph 单轮 Agent 图。"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from langgraph.graph import END, StateGraph

from enterpriseagent.agent.nodes import (
    AgentDependencies,
    business_node,
    knowledge_node,
    respond_node,
    route_node,
    route_selector,
)
from enterpriseagent.agent.state import AgentState
from enterpriseagent.events import (
    EventType,
    emit_control_terminal,
    emit_error_terminal,
    emit_event,
    emit_started,
)
from enterpriseagent.request_control import (
    RequestControl,
    RequestControlError,
    check_request_control,
)
from enterpriseagent.schemas.agent import AgentIntent, AgentResult, AgentStatus


def _node_with_events(
    node_name: str,
    deps: AgentDependencies,
    node_func: Callable[[AgentState, AgentDependencies], AgentState],
    state: AgentState,
) -> AgentState:
    sink = deps.event_sink
    started = time.perf_counter()
    emit_event(sink, EventType.NODE_STARTED, {"node": node_name})
    try:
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
    status: Any = result.get("status") if isinstance(result, dict) else None
    status_text = getattr(status, "value", str(status)) if status is not None else "completed"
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


def build_agent_graph(deps: AgentDependencies):
    graph = StateGraph(AgentState)
    graph.add_node(
        "route",
        lambda state: _node_with_events("route", deps, route_node, state),
    )
    graph.add_node(
        "knowledge",
        lambda state: _node_with_events("knowledge", deps, knowledge_node, state),
    )
    graph.add_node(
        "business",
        lambda state: _node_with_events("business", deps, business_node, state),
    )
    graph.add_node(
        "respond",
        lambda state: _node_with_events("respond", deps, respond_node, state),
    )
    graph.set_entry_point("route")
    graph.add_conditional_edges(
        "route",
        route_selector,
        {
            "knowledge": "knowledge",
            "business": "business",
            "respond": "respond",
        },
    )
    graph.add_edge("knowledge", "respond")
    graph.add_edge("business", "respond")
    graph.add_edge("respond", END)
    return graph.compile()


def run_agent(
    question: str,
    deps: AgentDependencies,
    *,
    request_control: RequestControl | None = None,
    event_sink: Any | None = None,
) -> AgentResult:
    if request_control is not None:
        deps = replace(deps, request_control=request_control)
    if event_sink is not None:
        deps = replace(deps, event_sink=event_sink)
    sink = deps.event_sink
    emit_started(sink, path="single")
    try:
        check_request_control(deps.request_control)
        if not question.strip():
            raise ValueError("问题不能为空")
        app = build_agent_graph(deps)
        state: AgentState = {
            "question": question.strip(),
            "intent": None,
            "tool_name": None,
            "tool_arguments": {},
            "tool_result": None,
            "rag_result": None,
            "answer": "",
            "citations": [],
            "status": None,
            "error": None,
            "routing_mode": "none",
            "execution_trace": [],
            "token_usage": {},
            "latencies_ms": {},
        }
        final_state = app.invoke(state)
        check_request_control(deps.request_control)
    except RequestControlError as error:
        emit_control_terminal(sink, error)
        raise
    except Exception:
        emit_error_terminal(sink, category="single_execution_error")
        raise
    return AgentResult(
        status=final_state.get("status") or AgentStatus.ERROR,
        question=question.strip(),
        intent=final_state.get("intent") or AgentIntent.UNSUPPORTED,
        tool_name=final_state.get("tool_name"),
        answer=final_state.get("answer", ""),
        citations=final_state.get("citations", []),
        tool_result=final_state.get("tool_result"),
        rag_result=final_state.get("rag_result"),
        routing_mode=final_state.get("routing_mode", "none"),
        token_usage=final_state.get("token_usage", {}),
        latencies_ms=final_state.get("latencies_ms", {}),
        execution_trace=final_state.get("execution_trace", []),
        error=final_state.get("error"),
    )
