"""进程内受控多轮会话，与可信 UserContext 绑定。"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from enterpriseagent.agent.agentic import run_agentic
from enterpriseagent.agent.nodes import AgentDependencies
from enterpriseagent.events import (
    emit_control_terminal,
    emit_error_terminal,
    emit_started,
)
from enterpriseagent.llm.token_budget import (
    DEFAULT_HISTORY_TOKEN_BUDGET,
    estimate_messages_tokens,
)
from enterpriseagent.request_control import (
    RequestControlError,
    call_with_request_control,
    check_request_control,
)
from enterpriseagent.schemas.agent import AgentIntent, AgentResult, AgentStatus
from enterpriseagent.schemas.llm import ChatMessage, ChatRole
from enterpriseagent.tools.business import (
    BusinessIdentityInvalid,
    BusinessIdentityUnavailable,
    BusinessPermissionError,
    BusinessRecordNotFound,
    assert_employee_access,
    load_user_context,
)

MAX_HISTORY_MESSAGES = 8
MAX_BUSINESS_FACTS = 4
FACT_TTL_SECONDS = 300.0


class SessionSnapshot(BaseModel):
    """可持久化的会话状态；不包含运行时客户端、锁或权限对象。"""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1)
    owner_employee_id: str = Field(min_length=1)
    mode: str = Field(min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)
    business_evidence: list[dict[str, Any]] = Field(default_factory=list)
    history_targets: list[str] = Field(default_factory=list)
    default_year: int | None = None
    structured_context: dict[str, Any] = Field(default_factory=dict)
    history_token_budget_tokens: int = Field(
        default=DEFAULT_HISTORY_TOKEN_BUDGET,
        gt=0,
    )
    fact_ttl_seconds: float = Field(default=FACT_TTL_SECONDS, ge=0.0)
    token_usage: dict[str, int] = Field(default_factory=dict)
    token_usage_available: dict[str, bool] = Field(default_factory=dict)
    committed_execution_ids: list[str] = Field(default_factory=list)
    created_at: float = Field(ge=0.0)
    last_accessed_at: float = Field(ge=0.0)


@dataclass(frozen=True)
class PreparedTurn:
    """会话一轮执行前的运行时准备结果；不进入持久化快照。"""

    deps: AgentDependencies
    history: list[ChatMessage]
    prior_business_evidence: list[dict[str, Any]]
    failure: AgentResult | None = None


class ChatSession:
    """单用户进程内会话；不持久化、不跨用户共享。"""

    def __init__(
        self,
        deps: AgentDependencies,
        *,
        runner: Callable[..., AgentResult] | None = None,
    ) -> None:
        self.deps = deps
        self._runner = runner or run_agentic
        self.history: list[ChatMessage] = []
        self.business_evidence: list[dict[str, Any]] = []
        self.history_targets: set[str] = set()
        self.default_year: int | None = None
        self.structured_context: dict[str, Any] = {}
        self.fact_ttl_seconds = FACT_TTL_SECONDS
        settings = getattr(getattr(deps, "rag_pipeline", None), "settings", None)
        configured_budget = getattr(
            settings,
            "llm_history_token_budget",
            DEFAULT_HISTORY_TOKEN_BUDGET,
        )
        try:
            history_budget = int(configured_budget)
        except (TypeError, ValueError):
            history_budget = DEFAULT_HISTORY_TOKEN_BUDGET
        self.history_token_budget_tokens = (
            history_budget if history_budget > 0 else DEFAULT_HISTORY_TOKEN_BUDGET
        )
        self.token_usage: dict[str, int] = {}
        self.token_usage_available: dict[str, bool] = {}
        self.committed_execution_ids: set[str] = set()

    def to_snapshot(
        self,
        *,
        session_id: str,
        owner_employee_id: str,
        mode: str,
        created_at: float,
        last_accessed_at: float,
    ) -> SessionSnapshot:
        """导出可持久化状态；运行时 deps 与锁不进入快照。"""

        return SessionSnapshot(
            session_id=session_id,
            owner_employee_id=owner_employee_id,
            mode=mode,
            history=[message.model_copy(deep=True) for message in self.history],
            business_evidence=copy.deepcopy(self.business_evidence),
            history_targets=sorted(self.history_targets),
            default_year=self.default_year,
            structured_context=copy.deepcopy(self.structured_context),
            history_token_budget_tokens=self.history_token_budget_tokens,
            fact_ttl_seconds=self.fact_ttl_seconds,
            token_usage=dict(self.token_usage),
            token_usage_available=dict(self.token_usage_available),
            committed_execution_ids=sorted(self.committed_execution_ids),
            created_at=float(created_at),
            last_accessed_at=float(last_accessed_at),
        )

    def restore_snapshot(self, snapshot: SessionSnapshot) -> None:
        """从持久化快照恢复数据字段；运行时依赖由外部重新构造。"""

        self.history = [
            message.model_copy(deep=True) for message in snapshot.history
        ]
        self.business_evidence = copy.deepcopy(snapshot.business_evidence)
        self.history_targets = set(snapshot.history_targets)
        self.default_year = snapshot.default_year
        self.structured_context = copy.deepcopy(snapshot.structured_context)
        self.history_token_budget_tokens = snapshot.history_token_budget_tokens
        self.fact_ttl_seconds = snapshot.fact_ttl_seconds
        self.token_usage = dict(snapshot.token_usage)
        self.token_usage_available = dict(snapshot.token_usage_available)
        self.committed_execution_ids = set(snapshot.committed_execution_ids)
        self._trim_history()

    def validate_restored_state(self) -> None:
        """恢复后按当前可信身份/权限和 UTC TTL 复核历史证据。"""

        self._validated_business_evidence()

    def _clear_context(self) -> None:
        self.history.clear()
        self.business_evidence.clear()
        self.history_targets.clear()
        self.default_year = None
        self.structured_context.clear()

    def _identity_failure(
        self,
        question: str,
        *,
        status: AgentStatus,
        answer: str,
        error: str,
        elapsed_ms: float,
    ) -> AgentResult:
        self._clear_context()
        return AgentResult(
            status=status,
            question=question.strip(),
            intent=AgentIntent.AGENTIC,
            answer=answer,
            routing_mode="none",
            token_usage={},
            token_usage_available={},
            session_token_usage=dict(self.token_usage),
            session_token_usage_available=dict(self.token_usage_available),
            latencies_ms={
                "identity_refresh_ms": round(elapsed_ms, 3),
                "total_ms": round(elapsed_ms, 3),
            },
            execution_trace=[
                {
                    "node": "identity_refresh",
                    "status": status.value,
                    "elapsed_ms": round(elapsed_ms, 3),
                }
            ],
            error=error,
        )

    def _refresh_identity(
        self,
        question: str,
        started: float,
    ) -> AgentResult | None:
        """每轮刷新身份；失败时失败关闭，返回安全结果且不执行 Agent。"""

        control = self.deps.request_control
        check_request_control(control)
        fetch_one = getattr(self.deps.db_client, "fetch_one", None)
        if not callable(fetch_one):
            return self._identity_failure(
                question,
                status=AgentStatus.ERROR,
                answer="身份验证失败，请稍后重试。",
                error="身份查询接口不可用",
                elapsed_ms=1000 * (time.perf_counter() - started),
            )
        try:
            fresh = call_with_request_control(
                load_user_context,
                self.deps.db_client,
                self.deps.user_context.employee_id,
                request_control=control,
            )
            check_request_control(control)
        except RequestControlError:
            raise
        except BusinessRecordNotFound:
            return self._identity_failure(
                question,
                status=AgentStatus.PERMISSION_DENIED,
                answer="当前身份无效或已失效，请重新登录。",
                error="当前员工不存在",
                elapsed_ms=1000 * (time.perf_counter() - started),
            )
        except BusinessIdentityInvalid as error:
            return self._identity_failure(
                question,
                status=AgentStatus.PERMISSION_DENIED,
                answer="当前身份无效或已失效，请重新登录。",
                error=str(error),
                elapsed_ms=1000 * (time.perf_counter() - started),
            )
        except BusinessIdentityUnavailable as error:
            return self._identity_failure(
                question,
                status=AgentStatus.ERROR,
                answer="身份验证失败，请稍后重试。",
                error=str(error),
                elapsed_ms=1000 * (time.perf_counter() - started),
            )
        except Exception as error:  # noqa: BLE001 - 身份验证失败必须失败关闭
            return self._identity_failure(
                question,
                status=AgentStatus.ERROR,
                answer="身份验证失败，请稍后重试。",
                error=f"{type(error).__name__}: {str(error)[:200]}",
                elapsed_ms=1000 * (time.perf_counter() - started),
            )
        if fresh != self.deps.user_context:
            self.deps = replace(self.deps, user_context=fresh)
            self._clear_context()
        return None

    @staticmethod
    def _evidence_targets(evidence: dict[str, Any]) -> set[str]:
        targets: set[str] = set()
        result = evidence.get("result")
        if isinstance(result, dict):
            employee_id = result.get("employee_id")
            if isinstance(employee_id, str):
                targets.add(employee_id)
        elif isinstance(result, list):
            for row in result:
                if isinstance(row, dict) and isinstance(row.get("employee_id"), str):
                    targets.add(row["employee_id"])
        arguments = evidence.get("arguments")
        if isinstance(arguments, dict) and isinstance(
            arguments.get("employee_id"), str
        ):
            targets.add(arguments["employee_id"])
        return targets

    def _validate_history_targets(self) -> bool:
        control = self.deps.request_control
        check_request_control(control)
        fetch_one = getattr(self.deps.db_client, "fetch_one", None)
        if not callable(fetch_one):
            return True
        try:
            for target in self.history_targets:
                check_request_control(control)
                call_with_request_control(
                    assert_employee_access,
                    self.deps.db_client,
                    self.deps.user_context,
                    target,
                    request_control=control,
                )
            check_request_control(control)
        except RequestControlError:
            raise
        except Exception:  # noqa: BLE001 - 历史文本可能含敏感数据，失败关闭
            return False
        return True

    def _validated_business_evidence(self) -> list[dict[str, Any]]:
        control = self.deps.request_control
        check_request_control(control)
        now = time.time()
        valid: list[dict[str, Any]] = []
        invalid = not self._validate_history_targets()
        for evidence in self.business_evidence:
            captured_at = evidence.get("captured_at")
            if not isinstance(captured_at, (int, float)) or (
                now - captured_at > self.fact_ttl_seconds
            ):
                invalid = True
                continue
            targets = self._evidence_targets(evidence)
            if not targets:
                invalid = True
                continue
            try:
                check_request_control(control)
                for target in targets:
                    check_request_control(control)
                    call_with_request_control(
                        assert_employee_access,
                        self.deps.db_client,
                        self.deps.user_context,
                        target,
                        request_control=control,
                    )
                check_request_control(control)
            except RequestControlError:
                raise
            except (BusinessPermissionError, BusinessRecordNotFound):
                invalid = True
                continue
            except Exception:  # noqa: BLE001 - 权限无法确认时失败关闭
                invalid = True
                continue
            valid.append(evidence)
        if invalid:
            self._clear_context()
            return []
        return valid

    def _update_business_facts(self, result: AgentResult) -> None:
        now = time.time()
        for evidence in result.business_evidence:
            self._update_default_year(evidence)
            if evidence.get("status") != AgentStatus.SUCCESS.value:
                continue
            targets = self._evidence_targets(evidence)
            if targets:
                self.history_targets.update(targets)
            key = (
                evidence.get("tool_name"),
                json.dumps(evidence.get("arguments"), sort_keys=True, default=str),
                json.dumps(evidence.get("result"), sort_keys=True, default=str),
            )
            if any(
                (
                    item.get("tool_name"),
                    json.dumps(item.get("arguments"), sort_keys=True, default=str),
                    json.dumps(item.get("result"), sort_keys=True, default=str),
                )
                == key
                for item in self.business_evidence
            ):
                continue
            self.business_evidence.append(
                {
                    **evidence,
                    "from_history": True,
                    "captured_at": now,
                }
            )
        self.business_evidence = self.business_evidence[-MAX_BUSINESS_FACTS:]

    def _update_default_year(self, evidence: dict[str, Any]) -> None:
        if evidence.get("tool_name") != "get_leave_balance":
            return
        arguments = evidence.get("arguments") or {}
        year = arguments.get("year")
        if isinstance(year, int):
            self.default_year = year

    def _history_turns(self) -> list[list[ChatMessage]]:
        """按用户消息起点划分完整轮次，保持工具调用/结果消息成组。"""

        turns: list[list[ChatMessage]] = []
        current: list[ChatMessage] = []
        for message in self.history:
            if message.role == ChatRole.USER and current:
                turns.append(current)
                current = [message]
            else:
                current.append(message)
        if current:
            turns.append(current)
        return turns

    def _trim_history(self) -> None:
        """同时受消息条数和 Token 预算限制，只保留最近的完整轮次。"""

        turns = self._history_turns()
        kept: list[ChatMessage] = []
        kept_tokens = 0
        for turn in reversed(turns):
            turn_tokens = estimate_messages_tokens(turn)
            if (
                len(turn) + len(kept) > MAX_HISTORY_MESSAGES
                or kept_tokens + turn_tokens > self.history_token_budget_tokens
            ):
                break
            kept = [*turn, *kept]
            kept_tokens += turn_tokens
        self.history = kept

    def _merge_usage(self, result: AgentResult) -> None:
        for key, value in result.token_usage.items():
            self.token_usage[key] = self.token_usage.get(key, 0) + value
            self.token_usage_available.setdefault(key, True)
        for key, is_available in result.token_usage_available.items():
            self.token_usage_available[key] = (
                self.token_usage_available.get(key, True) and is_available
            )

    def prepare_turn(self, question: str) -> PreparedTurn:
        """刷新身份与历史证据，返回本轮执行所需的运行时依赖。"""

        check_request_control(self.deps.request_control)
        started = time.perf_counter()
        failure = self._refresh_identity(question, started)
        if failure is not None:
            return PreparedTurn(
                deps=self.deps,
                history=[],
                prior_business_evidence=[],
                failure=failure,
            )
        prior_evidence = self._validated_business_evidence()
        deps = replace(self.deps, default_year=self.default_year)
        return PreparedTurn(
            deps=deps,
            history=list(self.history),
            prior_business_evidence=prior_evidence,
        )

    def commit_result(
        self,
        question: str,
        result: AgentResult,
        *,
        execution_id: str | None = None,
    ) -> tuple[AgentResult, bool]:
        """幂等提交一轮结果到会话历史、证据与 Token 统计。"""

        if execution_id is not None and execution_id in self.committed_execution_ids:
            return result, False
        self._update_business_facts(result)
        self._merge_usage(result)
        result = result.model_copy(
            update={
                "session_token_usage": dict(self.token_usage),
                "session_token_usage_available": dict(
                    self.token_usage_available
                ),
            }
        )
        self.history.append(
            ChatMessage(role=ChatRole.USER, content=question.strip())
        )
        if result.answer.strip():
            self.history.append(
                ChatMessage(role=ChatRole.ASSISTANT, content=result.answer)
            )
        self._trim_history()
        if execution_id is not None:
            self.committed_execution_ids.add(execution_id)
        return result, True

    def ask(self, question: str) -> AgentResult:
        sink = self.deps.event_sink
        emit_started(sink, path="session")
        if not question.strip():
            raise ValueError("问题不能为空")
        try:
            check_request_control(self.deps.request_control)
            prepared = self.prepare_turn(question)
            if prepared.failure is not None:
                return prepared.failure
            result = self._runner(
                question,
                prepared.deps,
                history=prepared.history,
                prior_business_evidence=prepared.prior_business_evidence,
            )
            check_request_control(self.deps.request_control)
            result, _ = self.commit_result(question, result)
            return result
        except RequestControlError as error:
            emit_control_terminal(sink, error)
            raise
        except Exception:
            emit_error_terminal(sink, category="session_error")
            raise
