"""进程内受控多轮会话，与可信 UserContext 绑定。"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from enterpriseagent.agent.agentic import run_agentic
from enterpriseagent.agent.nodes import AgentDependencies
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
        self.token_usage: dict[str, int] = {}
        self.token_usage_available: dict[str, bool] = {}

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
            fresh = load_user_context(
                self.deps.db_client,
                self.deps.user_context.employee_id,
            )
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
        fetch_one = getattr(self.deps.db_client, "fetch_one", None)
        if not callable(fetch_one):
            return True
        try:
            for target in self.history_targets:
                assert_employee_access(
                    self.deps.db_client,
                    self.deps.user_context,
                    target,
                )
        except Exception:  # noqa: BLE001 - 历史文本可能含敏感数据，失败关闭
            return False
        return True

    def _validated_business_evidence(self) -> list[dict[str, Any]]:
        now = time.monotonic()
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
                for target in targets:
                    assert_employee_access(
                        self.deps.db_client,
                        self.deps.user_context,
                        target,
                    )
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
        now = time.monotonic()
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

    def _trim_history(self) -> None:
        if len(self.history) > MAX_HISTORY_MESSAGES:
            self.history = self.history[-MAX_HISTORY_MESSAGES:]

    def _merge_usage(self, result: AgentResult) -> None:
        for key, value in result.token_usage.items():
            self.token_usage[key] = self.token_usage.get(key, 0) + value
            self.token_usage_available.setdefault(key, True)
        for key, is_available in result.token_usage_available.items():
            self.token_usage_available[key] = (
                self.token_usage_available.get(key, True) and is_available
            )

    def ask(self, question: str) -> AgentResult:
        if not question.strip():
            raise ValueError("问题不能为空")
        started = time.perf_counter()
        failure = self._refresh_identity(question, started)
        if failure is not None:
            return failure
        prior_evidence = self._validated_business_evidence()
        deps = replace(self.deps, default_year=self.default_year)
        result = self._runner(
            question,
            deps,
            history=self.history,
            prior_business_evidence=prior_evidence,
        )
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
        return result
