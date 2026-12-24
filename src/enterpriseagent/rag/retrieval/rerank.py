"""DashScope qwen3-rerank 轻量适配。

参考 Knowledge Copilot retrieval/rerank.py，保留严格索引校验、有限重试和
明确的 RRF fallback；配置通过 EnterpriseAgent Settings 注入。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

import httpx

from enterpriseagent.config import Settings
from enterpriseagent.request_control import (
    RequestControl,
    RequestControlError,
    wait_with_request_control,
)

RERANK_MODEL = "qwen3-rerank"
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
DEFAULT_INSTRUCT = (
    "Given a Chinese enterprise policy question, retrieve passages that answer the question."
)


class RerankConfigurationError(RuntimeError):
    """Reranker 配置缺失或非法。"""


@dataclass(frozen=True)
class RerankHit:
    chunk_id: str
    score: float
    source_index: int


@dataclass(frozen=True)
class RerankResult:
    status: Literal["success", "fallback"]
    hits: list[RerankHit] = field(default_factory=list)
    error: str | None = None
    token_usage: dict[str, int] | None = None
    latency_ms: float = 0.0
    attempts: int = 1
    request_id: str | None = None


def normalize_rerank_base_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/compatible-mode/v1"):
        base = base.removesuffix("/compatible-mode/v1") + "/api/v1"
    parsed = urlsplit(base)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or not (
            parsed.hostname.endswith(".maas.aliyuncs.com")
            or parsed.hostname == "dashscope.aliyuncs.com"
        )
        or parsed.path != "/api/v1"
    ):
        raise RerankConfigurationError("RERANK_BASE_URL 必须是可信的阿里云 DashScope 地址")
    return base


def parse_rerank_response(
    payload: object,
    chunk_ids: list[str],
    top_n: int,
) -> tuple[list[RerankHit] | None, str | None]:
    if not isinstance(payload, dict):
        return None, "response_not_object"
    if payload.get("code"):
        return None, f"api_error: {payload.get('code')}"
    output = payload.get("output")
    if not isinstance(output, dict):
        return None, "missing_output"
    rows = output.get("results")
    if not isinstance(rows, list) or not rows:
        return None, "missing_results"

    hits: list[RerankHit] = []
    used: set[int] = set()
    for row in rows:
        if not isinstance(row, dict):
            return None, "result_not_object"
        index = row.get("index")
        if type(index) is not int or not 0 <= index < len(chunk_ids):
            return None, "result_index_out_of_range"
        if index in used:
            return None, "duplicate_result_index"
        used.add(index)
        score = row.get("relevance_score")
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            return None, "invalid_relevance_score"
        score_value = float(score)
        if not math.isfinite(score_value):
            return None, "non_finite_relevance_score"
        hits.append(
            RerankHit(
                chunk_id=chunk_ids[index],
                score=score_value,
                source_index=index,
            )
        )
    hits.sort(key=lambda hit: (-hit.score, hit.source_index))
    return hits[:top_n], None


def _retryable(error: Exception) -> bool:
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status in RETRYABLE_STATUS
    return isinstance(error, (httpx.TransportError, httpx.TimeoutException))


class DashScopeReranker:
    def __init__(self, client: httpx.Client, settings: Settings) -> None:
        base_url = settings.rerank_base_url or settings.dashscope_base_url
        api_key = (
            settings.rerank_api_key.get_secret_value()
            if settings.rerank_api_key is not None
            else (
                settings.dashscope_api_key.get_secret_value()
                if settings.dashscope_api_key is not None
                else None
            )
        )
        if not base_url:
            raise RerankConfigurationError("RERANK_BASE_URL 或 DASHSCOPE_BASE_URL 未配置")
        if not api_key:
            raise RerankConfigurationError("RERANK_API_KEY 或 DASHSCOPE_API_KEY 未配置")
        if settings.rerank_model != RERANK_MODEL:
            raise RerankConfigurationError("当前阶段仅支持 qwen3-rerank")
        self.client = client
        self.settings = settings
        self.api_key = api_key
        self.endpoint = (
            normalize_rerank_base_url(base_url)
            + "/services/rerank/text-rerank/text-rerank"
        )

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        chunk_ids: list[str],
        top_n: int,
        request_control: RequestControl | None = None,
    ) -> RerankResult:
        if request_control is not None:
            request_control.check()
        if not query.strip():
            raise ValueError("rerank query 不能为空")
        if not documents:
            raise ValueError("rerank documents 不能为空")
        if len(documents) != len(chunk_ids):
            raise ValueError("documents 与 chunk_ids 长度必须一致")
        if top_n <= 0:
            raise ValueError("top_n 必须大于 0")

        body = {
            "model": self.settings.rerank_model,
            "input": {"query": query, "documents": documents},
            "parameters": {
                "top_n": min(top_n, len(documents)),
                "return_documents": False,
                "instruct": DEFAULT_INSTRUCT,
            },
        }
        started = time.perf_counter()
        attempts = self.settings.rerank_max_retries + 1
        last_error: str | None = None
        for attempt in range(1, attempts + 1):
            if request_control is not None:
                request_control.check()
            timeout = (
                request_control.timeout_for(self.settings.rerank_timeout)
                if request_control is not None
                else self.settings.rerank_timeout
            )
            try:
                response = self.client.post(
                    self.endpoint,
                    json=body,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    timeout=timeout,
                    follow_redirects=False,
                )
            except RequestControlError:
                raise
            except Exception as error:  # noqa: BLE001 - 统一转为 fallback
                if request_control is not None:
                    request_control.check()
                last_error = f"{type(error).__name__}: {str(error)[:200]}"
                if attempt < attempts and _retryable(error):
                    wait_with_request_control(
                        request_control,
                        min(2 ** (attempt - 1), 8),
                    )
                    continue
                return RerankResult(
                    status="fallback",
                    error=last_error,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    attempts=attempt,
                )

            if request_control is not None:
                request_control.check()
            if not response.is_success:
                last_error = f"HTTP {response.status_code}"
                if response.status_code in RETRYABLE_STATUS and attempt < attempts:
                    wait_with_request_control(
                        request_control,
                        min(2 ** (attempt - 1), 8),
                    )
                    continue
                if request_control is not None:
                    request_control.check()
                return RerankResult(
                    status="fallback",
                    error=last_error,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    attempts=attempt,
                )
            try:
                payload = response.json()
            except ValueError:
                last_error = "invalid_json_response"
                if attempt < attempts:
                    wait_with_request_control(
                        request_control,
                        min(2 ** (attempt - 1), 8),
                    )
                    continue
                if request_control is not None:
                    request_control.check()
                return RerankResult(
                    status="fallback",
                    error=last_error,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    attempts=attempt,
                )

            hits, parse_error = parse_rerank_response(
                payload,
                chunk_ids,
                min(top_n, len(documents)),
            )
            if hits is None:
                last_error = parse_error
                if attempt < attempts:
                    wait_with_request_control(
                        request_control,
                        min(2 ** (attempt - 1), 8),
                    )
                    continue
                if request_control is not None:
                    request_control.check()
                return RerankResult(
                    status="fallback",
                    error=last_error,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    attempts=attempt,
                )

            if request_control is not None:
                request_control.check()
            token_usage: dict[str, int] | None = None
            usage = payload.get("usage") if isinstance(payload, dict) else None
            if isinstance(usage, dict):
                total = usage.get("total_tokens")
                if type(total) is int and total >= 0:
                    token_usage = {"total": total}
            request_id = payload.get("request_id") if isinstance(payload, dict) else None
            return RerankResult(
                status="success",
                hits=hits,
                token_usage=token_usage,
                latency_ms=(time.perf_counter() - started) * 1000,
                attempts=attempt,
                request_id=request_id if isinstance(request_id, str) else None,
            )

        if request_control is not None:
            request_control.check()
        return RerankResult(
            status="fallback",
            error=last_error or "unknown_rerank_error",
            latency_ms=(time.perf_counter() - started) * 1000,
            attempts=attempts,
        )
