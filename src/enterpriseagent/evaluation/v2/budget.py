"""Evaluation V2 统一评估预算保护机制。

支持 LLM/Embedding/Rerank/Judge 分服务 Token 与调用次数预算、80% 预警、
达到预算禁止新请求、连续异常停止、停止原因持久化、Resume 恢复已消耗预算，
以及缺失 Token 用量时的保守停止。预算控制是应用层保护，不是供应商侧绝对费用上限。
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BUDGET_SCHEMA_VERSION = "phase7.0b-budget-v2"
BUDGET_SERVICES: tuple[str, ...] = ("llm", "embedding", "rerank", "judge")
BUDGET_CALL_COUNT_SEMANTICS: dict[str, Any] = {
    "counter": "logical_application_calls",
    "sdk_http_retries_counted": False,
    "provider_billed_calls_counted": False,
    "note": (
        "calls 表示应用层逻辑调用次数；OpenAI SDK 内部 HTTP 重试与供应商侧实际计费"
        "请求可能更多，需以供应商账单/配额为准。"
    ),
}
DEFAULT_WARNING_RATIO = 0.8
DEFAULT_MAX_CONSECUTIVE_ERRORS = 3


def _now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class ServiceBudget:
    """单个服务的 Token / 调用次数上限（None 表示不限制）。"""

    max_tokens: int | None = None
    max_calls: int | None = None

    def __post_init__(self) -> None:
        if self.max_tokens is not None and self.max_tokens < 0:
            raise ValueError("max_tokens 不能为负数")
        if self.max_calls is not None and self.max_calls < 0:
            raise ValueError("max_calls 不能为负数")

    def to_dict(self) -> dict[str, int | None]:
        return {"max_tokens": self.max_tokens, "max_calls": self.max_calls}

    @classmethod
    def from_dict(cls, payload: Any) -> ServiceBudget:
        if not isinstance(payload, dict):
            raise TypeError("service budget 必须为对象")
        return cls(
            max_tokens=payload.get("max_tokens"),
            max_calls=payload.get("max_calls"),
        )


@dataclass(frozen=True)
class BudgetPolicy:
    """统一预算策略。"""

    services: dict[str, ServiceBudget] = field(default_factory=dict)
    warning_ratio: float = DEFAULT_WARNING_RATIO
    max_consecutive_errors: int = DEFAULT_MAX_CONSECUTIVE_ERRORS

    def __post_init__(self) -> None:
        if not 0.0 < self.warning_ratio <= 1.0:
            raise ValueError("warning_ratio 必须在 (0, 1] 范围内")
        if self.max_consecutive_errors < 1:
            raise ValueError("max_consecutive_errors 必须大于 0")
        unknown = sorted(set(self.services) - set(BUDGET_SERVICES))
        if unknown:
            raise ValueError(f"未知预算服务：{', '.join(unknown)}")
        for service, budget in self.services.items():
            if not isinstance(budget, ServiceBudget):
                raise TypeError(f"服务 {service} 的预算必须为 ServiceBudget")

    def budget_for(self, service: str) -> ServiceBudget:
        if service not in BUDGET_SERVICES:
            raise ValueError(f"未知预算服务：{service}")
        return self.services.get(service, ServiceBudget())

    def has_limits(self) -> bool:
        return any(
            budget.max_tokens is not None or budget.max_calls is not None
            for budget in self.services.values()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "services": {
                service: self.services.get(service, ServiceBudget()).to_dict()
                for service in BUDGET_SERVICES
            },
            "warning_ratio": self.warning_ratio,
            "max_consecutive_errors": self.max_consecutive_errors,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> BudgetPolicy:
        if not isinstance(payload, dict):
            raise TypeError("budget policy 必须为对象")
        raw_services = payload.get("services") or {}
        if not isinstance(raw_services, dict):
            raise TypeError("budget policy.services 必须为对象")
        services = {
            str(service): ServiceBudget.from_dict(value)
            for service, value in raw_services.items()
        }
        return cls(
            services=services,
            warning_ratio=float(payload.get("warning_ratio", DEFAULT_WARNING_RATIO)),
            max_consecutive_errors=int(
                payload.get(
                    "max_consecutive_errors", DEFAULT_MAX_CONSECUTIVE_ERRORS
                )
            ),
        )


@dataclass
class ServiceConsumption:
    tokens: int = 0
    calls: int = 0
    unknown_usage_calls: int = 0
    acknowledged_unknown_usage_calls: int = 0
    consecutive_errors: int = 0
    total_errors: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "tokens": self.tokens,
            "calls": self.calls,
            "unknown_usage_calls": self.unknown_usage_calls,
            "acknowledged_unknown_usage_calls": self.acknowledged_unknown_usage_calls,
            "consecutive_errors": self.consecutive_errors,
            "total_errors": self.total_errors,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> ServiceConsumption:
        if not isinstance(payload, dict):
            raise TypeError("budget consumption 必须为对象")
        return cls(
            tokens=int(payload.get("tokens", 0) or 0),
            calls=int(payload.get("calls", 0) or 0),
            unknown_usage_calls=int(payload.get("unknown_usage_calls", 0) or 0),
            acknowledged_unknown_usage_calls=int(
                payload.get("acknowledged_unknown_usage_calls", 0) or 0
            ),
            consecutive_errors=int(payload.get("consecutive_errors", 0) or 0),
            total_errors=int(payload.get("total_errors", 0) or 0),
        )


@dataclass(frozen=True)
class BudgetDecision:
    allowed: bool
    service: str | None = None
    reason: str | None = None
    warning: bool = False


def _service_for_usage_key(key: str) -> str:
    lowered = key.lower()
    if lowered.startswith(("query_embedding", "embedding")):
        return "embedding"
    if lowered.startswith("rerank"):
        return "rerank"
    if lowered.startswith("judge"):
        return "judge"
    return "llm"


def _usage_key_family(key: str) -> tuple[str, str]:
    lowered = key.lower()
    for suffix in ("_prompt", "_completion", "_total"):
        if lowered.endswith(suffix):
            return key[: -len(suffix)], suffix.removeprefix("_")
    return key, "value"


def _extract_service_usage(
    token_usage: dict[str, Any] | None,
    token_usage_available: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """按服务归类记录 Token 用量。

    - Embedding / Rerank 使用对应前缀/键；其余 LLM/Agent/Router/Verifier token 归入 LLM。
    - 以调用族（key 去掉 _prompt/_completion/_total）为粒度：族内存在 *_total 时只累计 total，
      否则累计 prompt/completion/value；避免混合格式漏计或重复计数。
    - token_usage_available 中显式 false（即使数值键因缺失未写入）视为未知用量，不当作 0。
    - 某服务完全没有任何键/可用性标记时视为未调用并省略；有键但值非法/不可用则 tokens=None。
    """

    usage_dict = token_usage if isinstance(token_usage, dict) else {}
    available_raw = (
        token_usage_available if isinstance(token_usage_available, dict) else {}
    )
    numeric: dict[str, int] = {}
    invalid_keys: set[str] = set()
    for raw_key, value in usage_dict.items():
        key = str(raw_key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            numeric[key] = value
        else:
            invalid_keys.add(key)
    flagged_keys = {
        str(key)
        for key in available_raw
        if str(key) not in numeric and str(key) not in invalid_keys
    }
    all_keys = set(numeric) | invalid_keys | flagged_keys
    if not all_keys:
        return {}
    grouped: dict[str, list[str]] = {service: [] for service in BUDGET_SERVICES}
    for key in all_keys:
        grouped[_service_for_usage_key(key)].append(key)
    result: dict[str, dict[str, Any]] = {}
    for service, keys in grouped.items():
        if not keys:
            continue
        families: dict[str, list[str]] = {}
        for key in sorted(keys):
            family, _suffix = _usage_key_family(key)
            families.setdefault(family, []).append(key)
        tokens_total = 0
        available = True
        for family_keys in families.values():
            total_keys = [
                key
                for key in family_keys
                if _usage_key_family(key)[1] == "total"
            ]
            contributing = total_keys or family_keys
            for key in contributing:
                if key in invalid_keys or key not in numeric:
                    available = False
                    continue
                if key in available_raw and not bool(available_raw[key]):
                    available = False
                    continue
                tokens_total += numeric[key]
        result[service] = {
            "tokens": tokens_total if available else None,
            "calls": 1,
            "usage_available": available,
        }
    return result


class EvaluationBudget:
    """可持久化的评估预算状态机。"""

    def __init__(
        self,
        *,
        policy: BudgetPolicy | None = None,
        state_path: Path | None = None,
    ) -> None:
        self.policy = policy or BudgetPolicy()
        self.state_path = Path(state_path) if state_path is not None else None
        self.consumed: dict[str, ServiceConsumption] = {
            service: ServiceConsumption() for service in BUDGET_SERVICES
        }
        self.warnings: list[dict[str, Any]] = []
        self.stop_reason: str | None = None
        self.stopped_at: str | None = None
        self.updated_at: str = _now_iso()
        self.global_consecutive_errors: int = 0
        self.global_total_errors: int = 0
        self.processed_records: dict[str, str] = {}

    @property
    def stopped(self) -> bool:
        return bool(self.stop_reason)

    def bind_state_path(self, path: Path) -> None:
        self.state_path = Path(path)

    def _service_budget(self, service: str) -> ServiceBudget:
        return self.policy.budget_for(service)

    def _record_warning(
        self,
        *,
        service: str,
        metric: str,
        consumed: int,
        limit: int | None,
        ratio: float | None,
    ) -> dict[str, Any] | None:
        if limit is None or limit <= 0 or ratio is None:
            return None
        if ratio < self.policy.warning_ratio:
            return None
        if any(
            item.get("service") == service and item.get("metric") == metric
            for item in self.warnings
        ):
            return None
        warning = {
            "service": service,
            "metric": metric,
            "consumed": consumed,
            "limit": limit,
            "ratio": round(ratio, 6),
            "threshold": self.policy.warning_ratio,
            "warning_at": _now_iso(),
        }
        self.warnings.append(warning)
        return warning

    def _set_stop(self, reason: str) -> None:
        if self.stop_reason is None:
            self.stop_reason = reason
            self.stopped_at = _now_iso()
            self.updated_at = _now_iso()

    def stop(self, reason: str) -> None:
        self._set_stop(reason)
        self.persist()

    def before_call(
        self,
        service: str,
        *,
        calls: int = 1,
        estimated_tokens: int | None = None,
    ) -> BudgetDecision:
        """在发起新请求前检查预算；拒绝时不产生新的服务调用。"""

        budget = self._service_budget(service)
        if self.stop_reason is not None:
            return BudgetDecision(False, service, self.stop_reason)
        consumption = self.consumed[service]
        if budget.max_calls is not None and consumption.calls + calls > budget.max_calls:
            reason = f"calls_budget_exhausted:{service}"
            self._set_stop(reason)
            self.persist()
            return BudgetDecision(False, service, reason)
        if budget.max_tokens is not None:
            if consumption.unknown_usage_calls > 0:
                reason = f"conservative_stop_unknown_token_usage:{service}"
                self._set_stop(reason)
                self.persist()
                return BudgetDecision(False, service, reason)
            if consumption.tokens >= budget.max_tokens:
                reason = f"tokens_budget_exhausted:{service}"
                self._set_stop(reason)
                self.persist()
                return BudgetDecision(False, service, reason)
            if (
                estimated_tokens is not None
                and consumption.tokens + max(0, estimated_tokens) > budget.max_tokens
            ):
                reason = f"tokens_budget_exhausted:{service}"
                self._set_stop(reason)
                self.persist()
                return BudgetDecision(False, service, reason)
        warning = self._has_warning(service, budget, consumption)
        return BudgetDecision(True, service, None, warning)

    def before_task(self, services: tuple[str, ...] | None = None) -> BudgetDecision:
        """Runner 任务开始前检查所有已配置限制的服务。"""

        active_services = services or BUDGET_SERVICES
        for service in active_services:
            budget = self._service_budget(service)
            if (
                budget.max_tokens is None
                and budget.max_calls is None
                and self.stop_reason is None
            ):
                continue
            decision = self.before_call(service)
            if not decision.allowed:
                return decision
        return BudgetDecision(True, None, None, bool(self.warnings))

    def _has_warning(
        self,
        service: str,
        budget: ServiceBudget,
        consumption: ServiceConsumption,
    ) -> bool:
        if (
            budget.max_tokens
            and budget.max_tokens > 0
            and consumption.tokens / budget.max_tokens >= self.policy.warning_ratio
        ):
            return True
        if (
            budget.max_calls
            and budget.max_calls > 0
            and consumption.calls / budget.max_calls >= self.policy.warning_ratio
        ):
            return True
        return any(item.get("service") == service for item in self.warnings)

    def record_usage(
        self,
        service: str,
        *,
        tokens: int | None,
        calls: int = 1,
        usage_available: bool = True,
        estimated_tokens: int | None = None,
        _persist: bool = True,
    ) -> list[dict[str, Any]]:
        """记录一次或一批服务调用消耗；缺失 Token 用量时保守停止（若设 Token 上限）。"""

        if service not in BUDGET_SERVICES:
            raise ValueError(f"未知预算服务：{service}")
        consumption = self.consumed[service]
        budget = self._service_budget(service)
        consumption.calls += max(0, calls)
        new_warnings: list[dict[str, Any]] = []
        missing_usage = (
            not usage_available
            or tokens is None
            or isinstance(tokens, bool)
            or tokens < 0
        )
        if missing_usage:
            consumption.unknown_usage_calls += 1
            if estimated_tokens is not None and estimated_tokens >= 0:
                consumption.tokens += int(estimated_tokens)
            if budget.max_tokens is not None:
                self._set_stop(
                    f"conservative_stop_unknown_token_usage:{service}"
                )
        else:
            consumption.tokens += int(tokens)
        if budget.max_tokens is not None:
            if consumption.tokens >= budget.max_tokens:
                self._set_stop(f"tokens_budget_exhausted:{service}")
            warning = self._record_warning(
                service=service,
                metric="tokens",
                consumed=consumption.tokens,
                limit=budget.max_tokens,
                ratio=consumption.tokens / budget.max_tokens
                if budget.max_tokens
                else None,
            )
            if warning:
                new_warnings.append(warning)
        if budget.max_calls is not None:
            if consumption.calls >= budget.max_calls:
                self._set_stop(f"calls_budget_exhausted:{service}")
            warning = self._record_warning(
                service=service,
                metric="calls",
                consumed=consumption.calls,
                limit=budget.max_calls,
                ratio=consumption.calls / budget.max_calls
                if budget.max_calls
                else None,
            )
            if warning:
                new_warnings.append(warning)
        self.updated_at = _now_iso()
        if _persist:
            self.persist()
        return new_warnings

    def record_success(
        self,
        service: str | None = None,
        *,
        _persist: bool = True,
    ) -> None:
        if service is not None:
            if service not in BUDGET_SERVICES:
                raise ValueError(f"未知预算服务：{service}")
            self.consumed[service].consecutive_errors = 0
        self.global_consecutive_errors = 0
        self.updated_at = _now_iso()
        if _persist:
            self.persist()

    def record_error(
        self,
        service: str | None = None,
        *,
        error: str | None = None,
        _persist: bool = True,
    ) -> None:
        """记录异常并检查连续异常停止；不持久化原始异常文本以避免敏感信息。"""

        del error  # 不把可能包含敏感信息的原始异常写入持久化状态
        self.global_consecutive_errors += 1
        self.global_total_errors += 1
        if service is not None:
            if service not in BUDGET_SERVICES:
                raise ValueError(f"未知预算服务：{service}")
            self.consumed[service].consecutive_errors += 1
            self.consumed[service].total_errors += 1
            if (
                self.consumed[service].consecutive_errors
                >= self.policy.max_consecutive_errors
            ):
                self._set_stop(f"consecutive_errors_exceeded:{service}")
        if self.global_consecutive_errors >= self.policy.max_consecutive_errors:
            self._set_stop("consecutive_errors_exceeded:global")
        self.updated_at = _now_iso()
        if _persist:
            self.persist()

    @staticmethod
    def _record_identity(data: dict[str, Any]) -> tuple[str, str]:
        task_key = str(data.get("task_key") or "").strip()
        if not task_key:
            system_name = str(data.get("system_name") or "").strip()
            sample_id = str(data.get("sample_id") or "").strip()
            if system_name and sample_id:
                task_key = f"{system_name}:{sample_id}"
        canonical = json.dumps(
            data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
        )
        fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return task_key or f"record:{fingerprint}", fingerprint

    def record_task_record(self, record: Any) -> list[dict[str, Any]]:
        """幂等累计 Runner 任务记录；同一任务键/指纹不会重复计数。"""

        data = (
            record.model_dump(mode="json")
            if hasattr(record, "model_dump")
            else dict(record)
        )
        task_key, fingerprint = self._record_identity(data)
        if task_key is not None:
            existing = self.processed_records.get(task_key)
            if existing is not None:
                if existing == fingerprint:
                    return []
                raise ValueError(
                    f"预算状态与已处理任务记录不一致：{task_key}"
                )
        outcome = str(data.get("task_outcome") or "")
        execution_status = str(data.get("execution_status") or "")
        if outcome in {"unsupported", "skipped", "not_applicable"} or (
            execution_status == "not_applicable"
        ):
            if task_key is not None:
                self.processed_records[task_key] = fingerprint
                self.updated_at = _now_iso()
                self.persist()
            return []
        is_error = outcome in {
            "failed",
            "timeout",
            "execution_error",
            "infrastructure_error",
            "system_error",
            "missing",
        } or execution_status in {"system_error", "infrastructure_error"}
        usage = data.get("token_usage")
        available = data.get("token_usage_available")
        extracted = _extract_service_usage(usage, available)
        warnings: list[dict[str, Any]] = []
        if not extracted:
            warnings.extend(
                self.record_usage(
                    "llm",
                    tokens=None,
                    calls=1,
                    usage_available=False,
                    _persist=False,
                )
            )
        else:
            for service, item in extracted.items():
                warnings.extend(
                    self.record_usage(
                        service,
                        tokens=item.get("tokens"),
                        calls=int(item.get("calls") or 1),
                        usage_available=bool(item.get("usage_available")),
                        _persist=False,
                    )
                )
        if is_error:
            self.record_error(None, _persist=False)
        else:
            self.record_success(None, _persist=False)
        if task_key is not None:
            existing = self.processed_records.get(task_key)
            if existing is not None and existing != fingerprint:
                raise ValueError(
                    f"预算状态与已处理任务记录不一致：{task_key}"
                )
            self.processed_records[task_key] = fingerprint
        self.updated_at = _now_iso()
        self.persist()
        return warnings

    def reconcile_records(self, records: list[Any]) -> list[dict[str, Any]]:
        """恢复时幂等对账：补齐已写入 results.jsonl 但未计入预算的任务。"""

        warnings: list[dict[str, Any]] = []
        for record in records:
            warnings.extend(self.record_task_record(record))
        return warnings

    def confirm_unknown_usage(self, service: str) -> None:
        """显式确认未知用量风险；不会因提高 Token 上限而自动解除保守停止。"""

        if service not in BUDGET_SERVICES:
            raise ValueError(f"未知预算服务：{service}")
        consumption = self.consumed[service]
        if consumption.unknown_usage_calls:
            consumption.acknowledged_unknown_usage_calls += (
                consumption.unknown_usage_calls
            )
            consumption.unknown_usage_calls = 0
        if self.stop_reason == f"conservative_stop_unknown_token_usage:{service}":
            self.stop_reason = None
            self.stopped_at = None
        self.updated_at = _now_iso()
        self.persist()

    def snapshot(self) -> dict[str, Any]:
        return {
            "schema_version": BUDGET_SCHEMA_VERSION,
            "call_count_semantics": dict(BUDGET_CALL_COUNT_SEMANTICS),
            "policy": self.policy.to_dict(),
            "consumed": {
                service: self.consumed[service].to_dict()
                for service in BUDGET_SERVICES
            },
            "processed_records": dict(sorted(self.processed_records.items())),
            "warnings": list(self.warnings),
            "stop_reason": self.stop_reason,
            "stopped": self.stopped,
            "stopped_at": self.stopped_at,
            "global_consecutive_errors": self.global_consecutive_errors,
            "global_total_errors": self.global_total_errors,
            "updated_at": self.updated_at,
        }

    def persist(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_name(self.state_path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as file:
            file.write(
                json.dumps(self.snapshot(), ensure_ascii=False, indent=2) + "\n"
            )
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, self.state_path)

    def _restore_payload(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            raise TypeError("预算状态文件必须为对象")
        if payload.get("schema_version") != BUDGET_SCHEMA_VERSION:
            raise ValueError("预算状态文件 schema 版本不兼容")
        raw_consumed = payload.get("consumed")
        if not isinstance(raw_consumed, dict):
            raise TypeError("预算状态文件缺少 consumed")
        for service in BUDGET_SERVICES:
            raw = raw_consumed.get(service)
            if raw is not None:
                self.consumed[service] = ServiceConsumption.from_dict(raw)
        raw_warnings = payload.get("warnings")
        if isinstance(raw_warnings, list):
            self.warnings = [
                dict(item) for item in raw_warnings if isinstance(item, dict)
            ]
        stop_reason = payload.get("stop_reason")
        self.stop_reason = str(stop_reason) if stop_reason else None
        stopped_at = payload.get("stopped_at")
        self.stopped_at = str(stopped_at) if stopped_at else None
        if self.stopped and self.stopped_at is None:
            self.stopped_at = _now_iso()
        raw_processed = payload.get("processed_records")
        if not isinstance(raw_processed, dict):
            raise TypeError("预算状态文件缺少 processed_records")
        processed: dict[str, str] = {}
        for key, value in raw_processed.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise TypeError("预算状态文件 processed_records 必须为字符串映射")
            processed[key] = value
        self.processed_records = processed
        self.global_consecutive_errors = int(
            payload.get("global_consecutive_errors", 0) or 0
        )
        self.global_total_errors = int(payload.get("global_total_errors", 0) or 0)
        updated_at = payload.get("updated_at")
        if updated_at:
            self.updated_at = str(updated_at)

    def restore_existing(self) -> bool:
        """如果 state_path 文件存在则恢复已消耗预算与停止原因。"""

        if self.state_path is None or not self.state_path.exists():
            return False
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"预算状态文件损坏：{error}") from error
        existing_policy_raw = payload.get("policy") if isinstance(payload, dict) else None
        if existing_policy_raw is not None:
            existing_policy = BudgetPolicy.from_dict(existing_policy_raw)
            if not self.policy.has_limits() and existing_policy.has_limits():
                self.policy = existing_policy
        self._restore_payload(payload)
        self._clear_stop_if_raised_limit()
        return True

    def _clear_stop_if_raised_limit(self) -> None:
        """仅对已知消耗超限的停止在提高上限后放行。

        未知 Token 用量停止（conservative_stop_unknown_token_usage）不会因
        已知消耗低于新上限而自动清除，必须调用 confirm_unknown_usage 显式确认。
        """

        if not self.stop_reason:
            return
        reason = self.stop_reason
        for prefix in ("tokens_budget_exhausted:",):
            if reason.startswith(prefix):
                service = reason.removeprefix(prefix)
                if service in BUDGET_SERVICES:
                    budget = self._service_budget(service)
                    if (
                        budget.max_tokens is None
                        or self.consumed[service].tokens < budget.max_tokens
                    ):
                        self.stop_reason = None
                        self.stopped_at = None
                return
        for prefix in ("calls_budget_exhausted:",):
            if reason.startswith(prefix):
                service = reason.removeprefix(prefix)
                if service in BUDGET_SERVICES:
                    budget = self._service_budget(service)
                    if (
                        budget.max_calls is None
                        or self.consumed[service].calls < budget.max_calls
                    ):
                        self.stop_reason = None
                        self.stopped_at = None
                return

    @classmethod
    def from_file(
        cls,
        state_path: Path,
        *,
        policy: BudgetPolicy | None = None,
    ) -> EvaluationBudget:
        budget = cls(policy=policy or BudgetPolicy(), state_path=state_path)
        budget.restore_existing()
        return budget


__all__ = [
    "BUDGET_CALL_COUNT_SEMANTICS",
    "BUDGET_SCHEMA_VERSION",
    "BUDGET_SERVICES",
    "DEFAULT_MAX_CONSECUTIVE_ERRORS",
    "DEFAULT_WARNING_RATIO",
    "BudgetDecision",
    "BudgetPolicy",
    "EvaluationBudget",
    "ServiceBudget",
    "ServiceConsumption",
    "_extract_service_usage",
]
