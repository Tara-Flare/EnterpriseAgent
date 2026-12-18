"""LangGraph 单轮 Agent 图。"""

from __future__ import annotations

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
from enterpriseagent.schemas.agent import AgentIntent, AgentResult, AgentStatus


def build_agent_graph(deps: AgentDependencies):
    graph = StateGraph(AgentState)
    graph.add_node("route", lambda state: route_node(state, deps))
    graph.add_node("knowledge", lambda state: knowledge_node(state, deps))
    graph.add_node("business", lambda state: business_node(state, deps))
    graph.add_node("respond", lambda state: respond_node(state, deps))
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


def run_agent(question: str, deps: AgentDependencies) -> AgentResult:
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
