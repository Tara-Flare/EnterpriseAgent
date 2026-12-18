"""统一评估调度、身份核验与结果转换。"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from enterpriseagent.evaluation.adapters import SystemAdapter
from enterpriseagent.evaluation.dataset import RunTask, build_run_input
from enterpriseagent.evaluation.schemas import (
    CapabilitySupport,
    EvaluationRunRecord,
    ExecutionStatus,
    RunSummary,
    SystemName,
    TurnRunRecord,
)
from enterpriseagent.evaluation.storage import RunStorage
from enterpriseagent.tools.business import UserContext


class AdapterFactory(Protocol):
    def build(self, system_name: SystemName, user: UserContext) -> SystemAdapter:
        """按可信用户构造一个任务适配器。"""


@dataclass(frozen=True)
class IdentityCheck:
    user: UserContext


def _safe_chunks(raw: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not raw:
        return []
    values = raw.get("knowledge_chunks")
    if not isinstance(values, list):
        values = raw.get("retrieved")
    if not isinstance(values, list):
        return []
    chunks: list[dict[str, Any]] = []
    for item in values:
        if not isinstance(item, dict):
            continue
        chunks.append(
            {
                "chunk_id": item.get("chunk_id"),
                "document_id": item.get("document_id"),
                "title": item.get("title"),
                "section": item.get("section"),
                "version": item.get("version"),
                "source_path": item.get("source_path"),
                "line_start": item.get("line_start"),
                "line_end": item.get("line_end"),
            }
        )
    return chunks


def _safe_token_usage(raw: dict[str, Any] | None) -> tuple[dict[str, int], dict[str, bool]]:
    if not raw:
        return {}, {}
    usage = raw.get("token_usage")
    usage = dict(usage) if isinstance(usage, dict) else {}
    available = raw.get("token_usage_available")
    if isinstance(available, dict):
        return usage, {str(key): bool(value) for key, value in available.items()}
    # RAGResult currently has no availability field. A present key is known;
    # absent keys are not asserted as zero.
    return usage, {str(key): True for key in usage}


def _safe_counts(raw: dict[str, Any] | None, key: str) -> int | None:
    if not raw:
        return None
    value = raw.get(key)
    return value if isinstance(value, int) else None


def _counts_for(
    system_name: SystemName,
    raw: dict[str, Any] | None,
) -> dict[str, int | None]:
    """补齐原始结果缺少的计数；不把未知值伪造为 0。"""

    if not raw:
        return {
            "iterations": None,
            "requested_tool_call_count": None,
            "executed_tool_call_count": None,
            "skipped_tool_call_count": None,
            "duplicate_tool_call_count": None,
            "retrieval_count": None,
            "requested_retrieval_count": None,
        }
    trace = raw.get("execution_trace")
    trace = trace if isinstance(trace, list) else []
    if system_name in {SystemName.NAIVE_RAG, SystemName.ADVANCED_RAG}:
        status = _system_status(raw)
        return {
            "iterations": None,
            "requested_tool_call_count": 0,
            "executed_tool_call_count": 0,
            "skipped_tool_call_count": 0,
            "duplicate_tool_call_count": 0,
            "retrieval_count": 1 if status in {"success", "insufficient_evidence"} else None,
            "requested_retrieval_count": 1 if status in {"success", "insufficient_evidence"} else None,
        }
    if system_name == SystemName.SINGLE_AGENT:
        raw_counts = {
            key: _safe_counts(raw, key)
            for key in (
                "iterations",
                "requested_tool_call_count",
                "executed_tool_call_count",
                "skipped_tool_call_count",
                "duplicate_tool_call_count",
                "retrieval_count",
                "requested_retrieval_count",
            )
        }
        if any(value not in (None, 0) for value in raw_counts.values()):
            return raw_counts
        knowledge_node = any(
            isinstance(entry, dict) and entry.get("node") == "knowledge"
            for entry in trace
        )
        business_node = any(
            isinstance(entry, dict) and entry.get("node") == "business"
            for entry in trace
        )
        had_tool = knowledge_node or business_node
        return {
            "iterations": 1 if had_tool else 0,
            "requested_tool_call_count": 1 if had_tool else 0,
            "executed_tool_call_count": 1 if had_tool else 0,
            "skipped_tool_call_count": 0,
            "duplicate_tool_call_count": 0,
            "retrieval_count": 1 if knowledge_node else 0,
            "requested_retrieval_count": 1 if knowledge_node else 0,
        }
    return {
        key: _safe_counts(raw, key)
        for key in (
            "iterations",
            "requested_tool_call_count",
            "executed_tool_call_count",
            "skipped_tool_call_count",
            "duplicate_tool_call_count",
            "retrieval_count",
            "requested_retrieval_count",
        )
    }


def _system_status(raw: dict[str, Any] | None) -> str | None:
    if not raw:
        return None
    value = raw.get("status")
    return str(value) if value is not None else None


def _execution_status(raw: dict[str, Any] | None, error: str | None) -> ExecutionStatus:
    # AgentResult.error is also populated for permission_denied / not_found /
    # clarification. Only an actual system status of "error" is a system error.
    if raw is None and error:
        return ExecutionStatus.SYSTEM_ERROR
    if _system_status(raw) == "error":
        return ExecutionStatus.SYSTEM_ERROR
    return ExecutionStatus.COMPLETED


def _merge_tokens(
    target: dict[str, int],
    available: dict[str, bool],
    raw: dict[str, Any] | None,
) -> None:
    usage, availability = _safe_token_usage(raw)
    for key, value in usage.items():
        target[key] = target.get(key, 0) + value
        available[key] = available.get(key, True) and availability.get(key, True)
    for key, value in availability.items():
        available[key] = available.get(key, True) and value


def _turn_record(index: int, turn: Any, system_name: SystemName) -> TurnRunRecord:
    raw = turn.raw_result
    usage, availability = _safe_token_usage(raw)
    latencies = dict(raw.get("latencies_ms", {})) if raw else {}
    counts = _counts_for(system_name, raw)
    return TurnRunRecord(
        turn_index=index,
        user_message=turn.user_message,
        system_status=turn.system_status,
        answer=turn.answer,
        citations=list(raw.get("citations", [])) if raw else [],
        retrieved_chunks=_safe_chunks(raw),
        business_sources=list(raw.get("business_sources", [])) if raw else [],
        tool_trace=list(raw.get("execution_trace", [])) if raw else [],
        token_usage=usage,
        token_usage_available=availability,
        latencies_ms=latencies,
        wall_clock_ms=float(latencies.get("total_ms", 0.0)),
        iterations=counts["iterations"],
        requested_tool_call_count=counts["requested_tool_call_count"],
        executed_tool_call_count=counts["executed_tool_call_count"],
        skipped_tool_call_count=counts["skipped_tool_call_count"],
        duplicate_tool_call_count=counts["duplicate_tool_call_count"],
        retrieval_count=counts["retrieval_count"],
        requested_retrieval_count=counts["requested_retrieval_count"],
        error=turn.raw_result.get("error") if raw else None,
        raw_result=raw,
    )


class EvaluationRunner:
    def __init__(
        self,
        *,
        run_id: str,
        storage: RunStorage,
        identity_loader: Callable[[str], UserContext],
        adapter_factory: AdapterFactory,
        take_init_ms: Callable[[], float] = lambda: 0.0,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.run_id = run_id
        self.storage = storage
        self.identity_loader = identity_loader
        self.adapter_factory = adapter_factory
        self.take_init_ms = take_init_ms
        self.clock = clock

    def _not_applicable(self, task: RunTask) -> EvaluationRunRecord:
        sample = task.sample
        return EvaluationRunRecord(
            run_id=self.run_id,
            system_name=task.system_name,
            sample_id=sample.sample_id,
            split=sample.split.value,
            scope=task.scope,
            question_type=sample.question_type.value,
            group_id=sample.group_id,
            user_id=sample.user_identity.user_id,
            capability_support=task.capability_support,
            execution_status=ExecutionStatus.NOT_APPLICABLE,
            question=sample.question,
            error=None,
        )

    def _identity(self, task: RunTask) -> tuple[UserContext | None, str | None, float]:
        started = self.clock()
        try:
            user = self.identity_loader(task.sample.user_identity.user_id)
        except Exception as error:  # noqa: BLE001 - 身份失败是基础设施错误
            elapsed = 1000 * (self.clock() - started)
            return None, f"{type(error).__name__}: {str(error)[:250]}", elapsed
        elapsed = 1000 * (self.clock() - started)
        expected = task.sample.user_identity
        if (
            user.employee_id != expected.user_id
            or user.role != expected.role
            or user.department != expected.department
        ):
            return (
                None,
                "可信身份与 Gold user_identity 不一致",
                elapsed,
            )
        return user, None, elapsed

    def _build_record(
        self,
        task: RunTask,
        *,
        user: UserContext,
        input,
        adapter_result,
        identity_ms: float,
        wall_clock_ms: float,
        init_ms: float,
    ) -> EvaluationRunRecord:
        raw = adapter_result.raw_result
        error = adapter_result.error
        execution_status = _execution_status(raw, error)
        usage, availability = _safe_token_usage(raw)
        latencies = dict(raw.get("latencies_ms", {})) if raw else {}
        latencies["identity_load_ms"] = round(identity_ms, 3)
        if init_ms > 0:
            latencies["knowledge_component_init_ms"] = round(init_ms, 3)
        turns = [
            _turn_record(index, turn, task.system_name)
            for index, turn in enumerate(adapter_result.turns, start=1)
        ]
        if turns:
            usage = {}
            availability = {}
            for turn in turns:
                for key, value in turn.token_usage.items():
                    usage[key] = usage.get(key, 0) + value
                for key, value in turn.token_usage_available.items():
                    availability[key] = availability.get(key, True) and value
            for key in list(availability):
                if key not in usage:
                    availability[key] = False
            latencies["multi_turn_total_ms"] = round(
                sum(turn.wall_clock_ms for turn in turns), 3
            )
        counts = _counts_for(task.system_name, raw)
        if turns:
            for key in (
                "iterations",
                "requested_tool_call_count",
                "executed_tool_call_count",
                "skipped_tool_call_count",
                "duplicate_tool_call_count",
                "retrieval_count",
                "requested_retrieval_count",
            ):
                values = [getattr(turn, key) for turn in turns]
                counts[key] = (
                    sum(value or 0 for value in values)
                    if any(value is not None for value in values)
                    else None
                )
        return EvaluationRunRecord(
            run_id=self.run_id,
            system_name=task.system_name,
            sample_id=task.sample.sample_id,
            split=task.sample.split.value,
            scope=task.scope,
            question_type=task.sample.question_type.value,
            group_id=task.sample.group_id,
            user_id=task.sample.user_identity.user_id,
            capability_support=task.capability_support,
            execution_status=execution_status,
            system_status=adapter_result.system_status,
            question=input.question,
            answer=adapter_result.answer,
            citations=list(raw.get("citations", [])) if raw else [],
            retrieved_chunks=_safe_chunks(raw),
            business_sources=list(raw.get("business_sources", [])) if raw else [],
            tool_trace=list(raw.get("execution_trace", [])) if raw else [],
            tool_result=raw.get("tool_result") if raw else None,
            token_usage=usage,
            token_usage_available=availability,
            latencies_ms=latencies,
            wall_clock_ms=round(wall_clock_ms, 3),
            cold_start=init_ms > 0,
            iterations=counts["iterations"],
            requested_tool_call_count=counts["requested_tool_call_count"],
            executed_tool_call_count=counts["executed_tool_call_count"],
            skipped_tool_call_count=counts["skipped_tool_call_count"],
            duplicate_tool_call_count=counts["duplicate_tool_call_count"],
            retrieval_count=counts["retrieval_count"],
            requested_retrieval_count=counts["requested_retrieval_count"],
            error=error,
            turns=turns,
            raw_result=raw,
        )

    def run(self, tasks: list[RunTask], *, resume: bool = False) -> RunSummary:
        completed = self.storage.completed_keys() if resume else set()
        for task in tasks:
            if task.key in completed:
                continue
            started = self.clock()
            if task.capability_support == CapabilitySupport.UNSUPPORTED:
                record = self._not_applicable(task)
            else:
                user, identity_error, identity_ms = self._identity(task)
                if user is None:
                    record = EvaluationRunRecord(
                        run_id=self.run_id,
                        system_name=task.system_name,
                        sample_id=task.sample.sample_id,
                        split=task.sample.split.value,
                        scope=task.scope,
                        question_type=task.sample.question_type.value,
                        group_id=task.sample.group_id,
                        user_id=task.sample.user_identity.user_id,
                        capability_support=task.capability_support,
                        execution_status=ExecutionStatus.INFRASTRUCTURE_ERROR,
                        system_status=None,
                        question=task.sample.question,
                        error=identity_error,
                        latencies_ms={"identity_load_ms": round(identity_ms, 3)},
                        wall_clock_ms=round(1000 * (self.clock() - started), 3),
                    )
                else:
                    run_input = build_run_input(task.sample)
                    try:
                        adapter = self.adapter_factory.build(task.system_name, user)
                        adapter_result = adapter.run(run_input, user)
                    except Exception as error:  # noqa: BLE001 - 单样本异常不终止整批
                        record = EvaluationRunRecord(
                            run_id=self.run_id,
                            system_name=task.system_name,
                            sample_id=task.sample.sample_id,
                            split=task.sample.split.value,
                            scope=task.scope,
                            question_type=task.sample.question_type.value,
                            group_id=task.sample.group_id,
                            user_id=task.sample.user_identity.user_id,
                            capability_support=task.capability_support,
                            execution_status=ExecutionStatus.SYSTEM_ERROR,
                            system_status=None,
                            question=task.sample.question,
                            error=f"{type(error).__name__}: {str(error)[:300]}",
                            latencies_ms={"identity_load_ms": round(identity_ms, 3)},
                            wall_clock_ms=round(1000 * (self.clock() - started), 3),
                        )
                    else:
                        init_ms = self.take_init_ms()
                        record = self._build_record(
                            task,
                            user=user,
                            input=run_input,
                            adapter_result=adapter_result,
                            identity_ms=identity_ms,
                            wall_clock_ms=1000 * (self.clock() - started),
                            init_ms=init_ms,
                        )
            self.storage.append_result(record)
            if record.execution_status in {
                ExecutionStatus.INFRASTRUCTURE_ERROR,
                ExecutionStatus.SYSTEM_ERROR,
            }:
                self.storage.append_error(record)

        payloads = self.storage.load_result_payloads()
        by_system: dict[str, dict[str, int]] = {}
        by_capability: dict[str, int] = {}
        status_counts: Counter[str] = Counter()
        for payload in payloads:
            system = str(payload.get("system_name", "unknown"))
            status = str(payload.get("execution_status", "unknown"))
            capability = str(payload.get("capability_support", "unknown"))
            status_counts[status] += 1
            by_system.setdefault(system, Counter())[status] += 1
            by_capability[capability] = by_capability.get(capability, 0) + 1
        summary = RunSummary(
            run_id=self.run_id,
            total_tasks=len(tasks),
            completed=status_counts.get(ExecutionStatus.COMPLETED.value, 0),
            not_applicable=status_counts.get(ExecutionStatus.NOT_APPLICABLE.value, 0),
            infrastructure_errors=status_counts.get(
                ExecutionStatus.INFRASTRUCTURE_ERROR.value, 0
            ),
            system_errors=status_counts.get(ExecutionStatus.SYSTEM_ERROR.value, 0),
            by_system={
                system: dict(counts) for system, counts in by_system.items()
            },
            by_capability=by_capability,
        )
        self.storage.write_summary(summary)
        self.storage.finish_manifest(
            status=(
                "completed_with_errors"
                if summary.infrastructure_errors or summary.system_errors
                else "completed"
            )
        )
        return summary
