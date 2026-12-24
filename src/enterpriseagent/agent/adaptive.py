"""Adaptive Routing：在 RAG、Single Agent 与 Agentic RAG 之间选择执行路径。"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from enterpriseagent.agent.agentic import run_agentic
from enterpriseagent.agent.context import ContextResolution, resolve_context
from enterpriseagent.agent.graph import run_agent
from enterpriseagent.agent.nodes import AgentDependencies
from enterpriseagent.agent.planning import explicit_required_tools
from enterpriseagent.agent.router import (
    AdaptiveRouteDecision,
    AdaptiveRouter,
    RouteName,
    RouteOutcome,
)
from enterpriseagent.agent.session import ChatSession
from enterpriseagent.agent.verifier import EvidenceVerifier
from enterpriseagent.events import (
    EventSink,
    EventType,
    emit_control_terminal,
    emit_error_terminal,
    emit_event,
    emit_started,
)
from enterpriseagent.rag.schemas import RAGResult
from enterpriseagent.request_control import (
    RequestControl,
    RequestControlError,
    call_with_request_control,
    check_request_control,
)
from enterpriseagent.schemas.agent import AgentIntent, AgentResult, AgentStatus
from enterpriseagent.schemas.llm import ChatMessage
from enterpriseagent.tools.business import summarize_expense_claims

_KNOWLEDGE_MODES = {"naive", "advanced"}
_BUSINESS_TRACE_IGNORED = {"selected_tool", "planned", "skipped", "duplicate"}


@dataclass(frozen=True)
class AdaptiveConfig:
    """Adaptive 配置；纯知识快速路径默认 Naive，可选证据终止策略。"""

    knowledge_mode: str = "naive"
    enable_evidence_termination: bool = False
    enable_evidence_verifier: bool = False
    enable_planning_optimization: bool = False
    enable_context_resolution: bool = False

    def __post_init__(self) -> None:
        if self.knowledge_mode not in _KNOWLEDGE_MODES:
            raise ValueError("knowledge_mode 必须是 naive 或 advanced")


def _resolve_config(
    deps: AgentDependencies,
    knowledge_mode: str | None,
    enable_evidence_termination: bool | None,
    enable_evidence_verifier: bool | None,
    enable_planning_optimization: bool | None,
    enable_context_resolution: bool | None,
) -> AdaptiveConfig:
    settings = getattr(deps.rag_pipeline, "settings", None)
    if knowledge_mode is None:
        knowledge_mode = getattr(settings, "adaptive_rag_mode", "naive")
    if enable_evidence_termination is None:
        enable_evidence_termination = bool(
            getattr(settings, "enable_evidence_termination", False)
        )
    if enable_evidence_verifier is None:
        enable_evidence_verifier = bool(
            getattr(settings, "enable_evidence_verifier", False)
        )
    if enable_planning_optimization is None:
        enable_planning_optimization = bool(
            getattr(settings, "enable_planning_optimization", False)
        )
    if enable_context_resolution is None:
        enable_context_resolution = bool(
            getattr(settings, "enable_context_resolution", False)
        )
    return AdaptiveConfig(
        knowledge_mode=knowledge_mode,
        enable_evidence_termination=enable_evidence_termination,
        enable_evidence_verifier=enable_evidence_verifier,
        enable_planning_optimization=enable_planning_optimization,
        enable_context_resolution=enable_context_resolution,
    )


def _merge_token_usage(
    usage: dict[str, int],
    available: dict[str, bool],
    extra_usage: dict[str, int],
    extra_available: dict[str, bool],
) -> None:
    for key, value in extra_usage.items():
        usage[key] = usage.get(key, 0) + value
    for key, value in extra_available.items():
        available[key] = available.get(key, True) and value


def _merge_latencies(target: dict[str, float], extra: dict[str, float]) -> None:
    for key, value in extra.items():
        if isinstance(value, (int, float)):
            target[key] = round(target.get(key, 0.0) + float(value), 3)


def _router_usage(outcome: RouteOutcome) -> tuple[dict[str, int], dict[str, bool]]:
    if outcome.calls <= 0:
        return {}, {}
    keys = {
        "prompt": "router_prompt",
        "completion": "router_completion",
        "total": "router_total",
    }
    usage_available = bool(
        outcome.usage is not None and outcome.usage.usage_available
    )
    if not usage_available or outcome.usage is None:
        return {}, {key: False for key in keys.values()}
    return (
        {
            "router_prompt": outcome.usage.prompt_tokens,
            "router_completion": outcome.usage.completion_tokens,
            "router_total": outcome.usage.total_tokens,
        },
        {key: True for key in keys.values()},
    )


def _route_trace_entry(outcome: RouteOutcome) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "node": "adaptive_route",
        "status": "fallback" if outcome.fallback else "selected",
        "route": outcome.decision.route.value,
        "reason": outcome.decision.reason,
        "router_calls": outcome.calls,
        "elapsed_ms": outcome.latency_ms,
    }
    if outcome.error:
        entry["error"] = outcome.error
    return entry


def _execute_trace_entry(path: str, result: AgentResult) -> dict[str, Any]:
    return {
        "node": "adaptive_execute",
        "path": path,
        "status": result.status.value,
        "iterations": result.iterations,
        "requested_tool_call_count": result.requested_tool_call_count,
        "executed_tool_call_count": result.executed_tool_call_count,
        "retrieval_count": result.retrieval_count,
        "elapsed_ms": round(float(result.latencies_ms.get("total_ms", 0.0)), 3),
    }


def _map_rag_status(status: str) -> AgentStatus:
    return {
        "success": AgentStatus.SUCCESS,
        "insufficient_evidence": AgentStatus.INSUFFICIENT_EVIDENCE,
        "error": AgentStatus.ERROR,
    }.get(status, AgentStatus.ERROR)


def _run_knowledge(
    question: str,
    deps: AgentDependencies,
    *,
    knowledge_mode: str,
    request_control: RequestControl | None = None,
    event_sink: EventSink | None = None,
) -> AgentResult:
    check_request_control(request_control)
    rag_result: RAGResult = call_with_request_control(
        deps.rag_pipeline.answer,
        question,
        deps.user_context.role,
        top_k=deps.top_k,
        mode=knowledge_mode,
        request_control=request_control,
        event_sink=event_sink,
    )
    check_request_control(request_control)
    status = _map_rag_status(rag_result.status)
    answer = rag_result.answer
    if not answer and status == AgentStatus.ERROR:
        answer = "知识检索失败，请稍后重试。"
    latencies = dict(rag_result.latencies_ms)
    retrieval_attempted = (
        rag_result.status in {"success", "insufficient_evidence"}
        or "retrieval_ms" in latencies
        or rag_result.retrieval_details is not None
    )
    retrieval_count = 1 if "retrieval_ms" in latencies else 0
    if rag_result.status in {"success", "insufficient_evidence"}:
        retrieval_count = 1
    return AgentResult(
        status=status,
        question=question.strip(),
        intent=AgentIntent.KNOWLEDGE,
        answer=answer,
        citations=rag_result.citations,
        rag_result=rag_result,
        routing_mode="adaptive_router",
        token_usage=dict(rag_result.token_usage),
        token_usage_available={
            str(key): True for key in rag_result.token_usage
        },
        latencies_ms=latencies,
        execution_trace=[],
        knowledge_chunks=list(rag_result.retrieved),
        business_evidence=[],
        business_sources=[],
        iterations=0,
        tool_call_count=0,
        requested_tool_call_count=0,
        executed_tool_call_count=0,
        skipped_tool_call_count=0,
        duplicate_tool_call_count=0,
        retrieval_count=retrieval_count,
        requested_retrieval_count=1 if retrieval_attempted else 0,
        error=rag_result.error,
    )


def _enrich_single_result(result: AgentResult) -> AgentResult:
    trace = list(result.execution_trace)
    business_evidence = list(result.business_evidence)
    business_entry = next(
        (
            entry
            for entry in trace
            if isinstance(entry, dict)
            and entry.get("node") == "business"
            and entry.get("tool_name")
        ),
        None,
    )
    if business_entry is not None and not business_evidence:
        tool_name = str(business_entry.get("tool_name"))
        status = str(business_entry.get("status") or result.status.value)
        arguments = business_entry.get("arguments") or {}
        computed = None
        if (
            tool_name == "get_expense_claims"
            and status == AgentStatus.SUCCESS.value
            and isinstance(result.tool_result, list)
        ):
            try:
                computed = summarize_expense_claims(result.tool_result)
            except Exception:  # noqa: BLE001 - 汇总仅作为附加证据
                computed = None
        business_evidence.append(
            {
                "tool_name": tool_name,
                "arguments": arguments,
                "status": status,
                "result": (
                    result.tool_result
                    if status == AgentStatus.SUCCESS.value
                    else None
                ),
                "computed": computed,
                "error": result.error if status != AgentStatus.SUCCESS.value else None,
            }
        )
    knowledge_chunks = list(result.knowledge_chunks)
    if not knowledge_chunks and result.rag_result is not None:
        knowledge_chunks = list(result.rag_result.retrieved)
    has_knowledge = any(
        isinstance(entry, dict) and entry.get("node") == "knowledge"
        for entry in trace
    )
    has_business = business_entry is not None
    had_tool = has_knowledge or has_business
    requested = result.requested_tool_call_count or (1 if had_tool else 0)
    executed = result.executed_tool_call_count or (1 if had_tool else 0)
    iterations = result.iterations or (1 if had_tool else 0)
    retrieval_count = result.retrieval_count or (1 if has_knowledge else 0)
    requested_retrieval = result.requested_retrieval_count or (
        1 if has_knowledge else 0
    )
    return result.model_copy(
        update={
            "business_evidence": business_evidence,
            "knowledge_chunks": knowledge_chunks,
            "iterations": iterations,
            "tool_call_count": result.tool_call_count or requested,
            "requested_tool_call_count": requested,
            "executed_tool_call_count": executed,
            "retrieval_count": retrieval_count,
            "requested_retrieval_count": requested_retrieval,
        }
    )


def _actual_tool_executed(result: AgentResult) -> bool:
    for entry in result.execution_trace:
        if not isinstance(entry, dict):
            continue
        if entry.get("node") != "business" or not entry.get("tool_name"):
            continue
        status = str(entry.get("status") or "")
        if status not in _BUSINESS_TRACE_IGNORED:
            return True
    return result.executed_tool_call_count > 0 and any(
        isinstance(entry, dict) and entry.get("node") == "business"
        for entry in result.execution_trace
    )


def _execute_single(
    question: str,
    deps: AgentDependencies,
    runner: Callable[[str, AgentDependencies], AgentResult],
) -> AgentResult:
    return _enrich_single_result(runner(question, deps))


def _execute_agentic(
    question: str,
    deps: AgentDependencies,
    *,
    history: list[ChatMessage],
    prior_business_evidence: list[dict[str, Any]],
    runner: Callable[..., AgentResult],
    enable_evidence_termination: bool,
    enable_planning_optimization: bool,
    enable_context_resolution: bool,
) -> AgentResult:
    agentic_deps = replace(
        deps,
        enable_evidence_termination=enable_evidence_termination,
        enable_planning_optimization=enable_planning_optimization,
        enable_context_resolution=enable_context_resolution,
    )
    return runner(
        question,
        agentic_deps,
        history=history or None,
        prior_business_evidence=prior_business_evidence or None,
    )


def _combine_upgrade(
    single_result: AgentResult,
    agentic_result: AgentResult,
    *,
    reason: str,
) -> AgentResult:
    usage: dict[str, int] = {}
    available: dict[str, bool] = {}
    _merge_token_usage(
        usage,
        available,
        single_result.token_usage,
        single_result.token_usage_available,
    )
    _merge_token_usage(
        usage,
        available,
        agentic_result.token_usage,
        agentic_result.token_usage_available,
    )
    latencies: dict[str, float] = {}
    _merge_latencies(latencies, single_result.latencies_ms)
    _merge_latencies(latencies, agentic_result.latencies_ms)
    trace = [
        _execute_trace_entry("single", single_result),
        *single_result.execution_trace,
        {
            "node": "adaptive_upgrade",
            "from": "single",
            "to": "agentic",
            "reason": reason,
            "status": single_result.status.value,
            "error": single_result.error,
        },
        _execute_trace_entry("agentic", agentic_result),
        *agentic_result.execution_trace,
    ]

    def combined_count(field: str) -> int:
        return int(getattr(single_result, field) or 0) + int(
            getattr(agentic_result, field) or 0
        )

    return agentic_result.model_copy(
        update={
            "token_usage": usage,
            "token_usage_available": available,
            "latencies_ms": latencies,
            "execution_trace": trace,
            "iterations": combined_count("iterations"),
            "tool_call_count": combined_count("tool_call_count"),
            "requested_tool_call_count": combined_count(
                "requested_tool_call_count"
            ),
            "executed_tool_call_count": combined_count(
                "executed_tool_call_count"
            ),
            "skipped_tool_call_count": combined_count(
                "skipped_tool_call_count"
            ),
            "duplicate_tool_call_count": combined_count(
                "duplicate_tool_call_count"
            ),
            "retrieval_count": combined_count("retrieval_count"),
            "requested_retrieval_count": combined_count(
                "requested_retrieval_count"
            ),
        }
    )


def _decorate_result(
    result: AgentResult,
    *,
    question: str,
    outcome: RouteOutcome,
    final_path: str,
    upgrade_reason: str | None = None,
    result_trace: list[dict[str, Any]] | None = None,
) -> AgentResult:
    router_usage, router_available = _router_usage(outcome)
    usage: dict[str, int] = {}
    available: dict[str, bool] = {}
    _merge_token_usage(usage, available, router_usage, router_available)
    _merge_token_usage(
        usage,
        available,
        result.token_usage,
        result.token_usage_available,
    )
    latencies: dict[str, float] = dict(result.latencies_ms)
    latencies["router_ms"] = round(outcome.latency_ms, 3)
    base_total = float(result.latencies_ms.get("total_ms") or 0.0)
    latencies["total_ms"] = round(base_total + outcome.latency_ms, 3)
    trace = result_trace if result_trace is not None else list(result.execution_trace)
    return result.model_copy(
        update={
            "question": question.strip(),
            "routing_mode": "adaptive_router",
            "initial_route": outcome.decision.route.value,
            "final_path": final_path,
            "route_reason": outcome.decision.reason,
            "route_upgrade_reason": upgrade_reason,
            "route_error": outcome.error,
            "router_calls": outcome.calls,
            "router_latency_ms": round(outcome.latency_ms, 3),
            "token_usage": usage,
            "token_usage_available": available,
            "latencies_ms": latencies,
            "execution_trace": [_route_trace_entry(outcome), *trace],
        }
    )


def _apply_context_fields(
    result: AgentResult,
    *,
    resolution: ContextResolution | None,
    elapsed_ms: float,
    config: AdaptiveConfig,
) -> AgentResult:
    latencies = dict(result.latencies_ms)
    if elapsed_ms > 0:
        latencies["context_resolution_ms"] = round(elapsed_ms, 3)
        latencies["total_ms"] = round(
            float(latencies.get("total_ms") or 0.0) + elapsed_ms,
            3,
        )
    updates: dict[str, Any] = {
        "planning_optimization_enabled": config.enable_planning_optimization,
        "context_resolution_enabled": config.enable_context_resolution,
        "latencies_ms": latencies,
    }
    if resolution is not None:
        updates.update(
            {
                "resolved_query": resolution.resolved_query,
                "inherited_conditions": resolution.inherited_conditions,
                "updated_conditions": resolution.updated_conditions,
                "context_resolution_status": resolution.status,
                "context_conditions": resolution.conditions,
            }
        )
    return result.model_copy(update=updates)


def _clarification_result(
    question: str,
    *,
    resolution: ContextResolution,
    elapsed_ms: float,
    config: AdaptiveConfig,
) -> AgentResult:
    outcome = RouteOutcome(
        decision=AdaptiveRouteDecision(
            route=RouteName.AGENTIC,
            reason="多轮上下文指代或条件不明确，先请求澄清",
        ),
        usage=None,
        latency_ms=0.0,
        calls=0,
        fallback=False,
        error=None,
    )
    result = AgentResult(
        status=AgentStatus.CLARIFICATION_REQUIRED,
        question=question.strip(),
        intent=AgentIntent.AGENTIC,
        answer=resolution.clarification or "请补充必要信息后重试。",
        token_usage={},
        token_usage_available={},
        latencies_ms={
            "total_ms": round(elapsed_ms, 3),
            "context_resolution_ms": round(elapsed_ms, 3),
        },
        execution_trace=[
            {
                "node": "context_resolution",
                "status": "clarification_required",
                "reason": resolution.clarification,
                "elapsed_ms": round(elapsed_ms, 3),
            }
        ],
    )
    result = _apply_context_fields(
        result,
        resolution=resolution,
        elapsed_ms=0.0,
        config=config,
    )
    return _decorate_result(
        result,
        question=question,
        outcome=outcome,
        final_path="clarification",
    )


def _maybe_verify(
    result: AgentResult,
    *,
    question: str,
    deps: AgentDependencies,
    config: AdaptiveConfig,
) -> AgentResult:
    check_request_control(deps.request_control)
    if not config.enable_evidence_verifier:
        return result
    return EvidenceVerifier(deps.llm_client).verify(
        question,
        deps.user_context,
        result,
        request_control=deps.request_control,
        event_sink=deps.event_sink,
    )


def run_adaptive(
    question: str,
    deps: AgentDependencies,
    *,
    history: list[ChatMessage] | None = None,
    prior_business_evidence: list[dict[str, Any]] | None = None,
    router: AdaptiveRouter | None = None,
    knowledge_mode: str | None = None,
    enable_evidence_termination: bool | None = None,
    enable_evidence_verifier: bool | None = None,
    enable_planning_optimization: bool | None = None,
    enable_context_resolution: bool | None = None,
    prior_context: dict[str, Any] | None = None,
    single_runner: Callable[[str, AgentDependencies], AgentResult] | None = None,
    agentic_runner: Callable[..., AgentResult] | None = None,
    request_control: RequestControl | None = None,
    event_sink: EventSink | None = None,
) -> AgentResult:
    """根据真实用户请求自适应选择 RAG/Single/Agentic，并记录路由与执行统计。"""

    if request_control is not None:
        deps = replace(deps, request_control=request_control)
    if event_sink is not None:
        deps = replace(deps, event_sink=event_sink)
    sink = deps.event_sink
    emit_started(sink, path="adaptive")
    try:
        return _run_adaptive_impl(
            question,
            deps,
            history=history,
            prior_business_evidence=prior_business_evidence,
            router=router,
            knowledge_mode=knowledge_mode,
            enable_evidence_termination=enable_evidence_termination,
            enable_evidence_verifier=enable_evidence_verifier,
            enable_planning_optimization=enable_planning_optimization,
            enable_context_resolution=enable_context_resolution,
            prior_context=prior_context,
            single_runner=single_runner,
            agentic_runner=agentic_runner,
        )
    except RequestControlError as error:
        emit_control_terminal(sink, error)
        raise
    except Exception:
        emit_error_terminal(sink, category="adaptive_execution_error")
        raise


def _run_adaptive_impl(
    question: str,
    deps: AgentDependencies,
    *,
    history: list[ChatMessage] | None = None,
    prior_business_evidence: list[dict[str, Any]] | None = None,
    router: AdaptiveRouter | None = None,
    knowledge_mode: str | None = None,
    enable_evidence_termination: bool | None = None,
    enable_evidence_verifier: bool | None = None,
    enable_planning_optimization: bool | None = None,
    enable_context_resolution: bool | None = None,
    prior_context: dict[str, Any] | None = None,
    single_runner: Callable[[str, AgentDependencies], AgentResult] | None = None,
    agentic_runner: Callable[..., AgentResult] | None = None,
) -> AgentResult:
    check_request_control(deps.request_control)
    if not question.strip():
        raise ValueError("问题不能为空")
    history = list(history or [])
    prior_evidence = list(prior_business_evidence or [])
    active_router = router or AdaptiveRouter(deps.llm_client)
    run_single = single_runner or run_agent
    run_agentic_fn = agentic_runner or run_agentic
    config = _resolve_config(
        deps,
        knowledge_mode,
        enable_evidence_termination,
        enable_evidence_verifier,
        enable_planning_optimization,
        enable_context_resolution,
    )
    mode = config.knowledge_mode
    resolution: ContextResolution | None = None
    context_elapsed = 0.0
    if config.enable_context_resolution:
        check_request_control(deps.request_control)
        context_started = time.perf_counter()
        resolution = resolve_context(
            question=question,
            history=history,
            prior_business_evidence=prior_evidence,
            user=deps.user_context,
            current_date=deps.current_date,
            prior_context=prior_context,
        )
        context_elapsed = round(1000 * (time.perf_counter() - context_started), 3)
        check_request_control(deps.request_control)
    if resolution is not None and resolution.status == "clarification_required":
        return _clarification_result(
            question,
            resolution=resolution,
            elapsed_ms=context_elapsed,
            config=config,
        )
    execution_question = (
        resolution.resolved_query
        if resolution is not None and resolution.resolved_query
        else question
    )

    sink = deps.event_sink
    emit_event(sink, EventType.ROUTE_STARTED, {"mode": "adaptive"})
    try:
        if history:
            outcome = RouteOutcome(
                decision=_history_route_decision(),
                usage=None,
                latency_ms=0.0,
                calls=0,
                fallback=False,
                error=None,
            )
        else:
            check_request_control(deps.request_control)
            outcome = call_with_request_control(
                active_router.classify,
                question=question,
                user=deps.user_context,
                history=[],
                request_control=deps.request_control,
            )
            check_request_control(deps.request_control)
    except RequestControlError as error:
        emit_event(
            sink,
            EventType.ROUTE_FINISHED,
            {
                "status": error.code,
                "route": "unknown",
                "fallback": False,
                "calls": 0,
                "latency_ms": 0.0,
                "error_category": error.code,
            },
        )
        raise
    except Exception as error:
        emit_event(
            sink,
            EventType.ROUTE_FINISHED,
            {
                "status": "error",
                "route": "unknown",
                "fallback": True,
                "calls": 1,
                "latency_ms": 0.0,
                "error_category": type(error).__name__,
            },
        )
        raise
    emit_event(
        sink,
        EventType.ROUTE_FINISHED,
        {
            "status": "selected",
            "route": outcome.decision.route.value,
            "fallback": outcome.fallback,
            "calls": outcome.calls,
            "latency_ms": outcome.latency_ms,
            "error_category": (
                "router_error" if outcome.error else None
            ),
        },
    )
    route = outcome.decision.route
    if route == RouteName.KNOWLEDGE:
        result = _run_knowledge(
            execution_question,
            deps,
            knowledge_mode=mode,
            request_control=deps.request_control,
            event_sink=sink,
        )
        result = result.model_copy(
            update={
                "execution_trace": [
                    _execute_trace_entry("knowledge", result),
                    *result.execution_trace,
                ]
            }
        )
        result = _apply_context_fields(
            result,
            resolution=resolution,
            elapsed_ms=context_elapsed,
            config=config,
        )
        result = _maybe_verify(
            result, question=execution_question, deps=deps, config=config
        )
        return _decorate_result(
            result,
            question=question,
            outcome=outcome,
            final_path="knowledge",
        )
    if route == RouteName.SINGLE:
        check_request_control(deps.request_control)
        single_result = _execute_single(execution_question, deps, run_single)
        check_request_control(deps.request_control)
        unsupported_without_tool = (
            single_result.status == AgentStatus.UNSUPPORTED
            and not _actual_tool_executed(single_result)
        )
        # 仅对 planning 明确识别出 >=2 个不同只读工具且 Single 已返回成功
        # 的请求做保守升级；权限拒绝、未找到、参数缺失或基础设施错误不升级。
        misrouted_multi_tool = (
            single_result.status == AgentStatus.SUCCESS
            and len(explicit_required_tools(execution_question, deps)) >= 2
        )
        if unsupported_without_tool or misrouted_multi_tool:
            upgrade_reason = (
                "single_misrouted_explicit_multi_tool_request"
                if misrouted_multi_tool
                else "single_returned_unsupported_without_executed_tool"
            )
            check_request_control(deps.request_control)
            agentic_result = _execute_agentic(
                execution_question,
                deps,
                history=history,
                prior_business_evidence=prior_evidence,
                runner=run_agentic_fn,
                enable_evidence_termination=config.enable_evidence_termination,
                enable_planning_optimization=config.enable_planning_optimization,
                enable_context_resolution=config.enable_context_resolution,
            )
            check_request_control(deps.request_control)
            combined = _combine_upgrade(
                single_result,
                agentic_result,
                reason=upgrade_reason,
            )
            combined = _apply_context_fields(
                combined,
                resolution=resolution,
                elapsed_ms=context_elapsed,
                config=config,
            )
            combined = _maybe_verify(
                combined, question=execution_question, deps=deps, config=config
            )
            return _decorate_result(
                combined,
                question=question,
                outcome=outcome,
                final_path="agentic",
                upgrade_reason=upgrade_reason,
            )
        single_result = single_result.model_copy(
            update={
                "execution_trace": [
                    _execute_trace_entry("single", single_result),
                    *single_result.execution_trace,
                ]
            }
        )
        single_result = _apply_context_fields(
            single_result,
            resolution=resolution,
            elapsed_ms=context_elapsed,
            config=config,
        )
        single_result = _maybe_verify(
            single_result, question=execution_question, deps=deps, config=config
        )
        return _decorate_result(
            single_result,
            question=question,
            outcome=outcome,
            final_path="single",
        )

    check_request_control(deps.request_control)
    agentic_result = _execute_agentic(
        execution_question,
        deps,
        history=history,
        prior_business_evidence=prior_evidence,
        runner=run_agentic_fn,
        enable_evidence_termination=config.enable_evidence_termination,
        enable_planning_optimization=config.enable_planning_optimization,
        enable_context_resolution=config.enable_context_resolution,
    )
    check_request_control(deps.request_control)
    agentic_result = agentic_result.model_copy(
        update={
            "execution_trace": [
                _execute_trace_entry("agentic", agentic_result),
                *agentic_result.execution_trace,
            ]
        }
    )
    agentic_result = _apply_context_fields(
        agentic_result,
        resolution=resolution,
        elapsed_ms=context_elapsed,
        config=config,
    )
    agentic_result = _maybe_verify(
        agentic_result, question=execution_question, deps=deps, config=config
    )
    return _decorate_result(
        agentic_result,
        question=question,
        outcome=outcome,
        final_path="agentic",
    )


def _history_route_decision():
    from enterpriseagent.agent.router import AdaptiveRouteDecision

    return AdaptiveRouteDecision(
        route=RouteName.AGENTIC,
        reason="存在已校验会话历史，初始版本保守交由 Agentic 处理",
    )


class AdaptiveChatSession(ChatSession):
    """复用 ChatSession 生命周期，按实际轮次和执行路径保存真实回答。"""

    def __init__(
        self,
        deps: AgentDependencies,
        *,
        knowledge_mode: str | None = None,
        enable_evidence_termination: bool | None = None,
        enable_evidence_verifier: bool | None = None,
        enable_planning_optimization: bool | None = None,
        enable_context_resolution: bool | None = None,
        router: AdaptiveRouter | None = None,
        single_runner: Callable[[str, AgentDependencies], AgentResult] | None = None,
        agentic_runner: Callable[..., AgentResult] | None = None,
    ) -> None:
        self._adaptive_knowledge_mode = knowledge_mode
        self._adaptive_enable_evidence_termination = enable_evidence_termination
        self._adaptive_enable_evidence_verifier = enable_evidence_verifier
        self._adaptive_enable_planning_optimization = enable_planning_optimization
        self._adaptive_enable_context_resolution = enable_context_resolution
        self._adaptive_router = router
        self._adaptive_single_runner = single_runner
        self._adaptive_agentic_runner = agentic_runner
        super().__init__(deps, runner=self._run_adaptive)

    def _run_adaptive(
        self,
        question: str,
        deps: AgentDependencies,
        *,
        history: list[ChatMessage] | None = None,
        prior_business_evidence: list[dict[str, Any]] | None = None,
    ) -> AgentResult:
        result = run_adaptive(
            question,
            deps,
            history=history,
            prior_business_evidence=prior_business_evidence,
            router=self._adaptive_router,
            knowledge_mode=self._adaptive_knowledge_mode,
            enable_evidence_termination=self._adaptive_enable_evidence_termination,
            enable_evidence_verifier=self._adaptive_enable_evidence_verifier,
            enable_planning_optimization=self._adaptive_enable_planning_optimization,
            enable_context_resolution=self._adaptive_enable_context_resolution,
            prior_context=self.structured_context,
            single_runner=self._adaptive_single_runner,
            agentic_runner=self._adaptive_agentic_runner,
            request_control=deps.request_control,
        )
        if result.context_resolution_status in {"resolved", "no_context"} or (
            result.context_conditions
        ):
            self.structured_context = dict(result.context_conditions)
        return result
