"""DashScope text-embedding-v4 轻量封装。

参考 Knowledge Copilot retrieval/dashscope.py，保留其输入保护、响应索引校验、
归一化和有限重试，但配置通过 EnterpriseAgent Settings 注入。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx
import numpy as np

from enterpriseagent.config import Settings
from enterpriseagent.request_control import (
    RequestControl,
    wait_with_request_control,
)

logger = logging.getLogger(__name__)

MAX_INPUT_BYTES = 8000
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class EmbeddingConfigurationError(RuntimeError):
    """Embedding 配置缺失或非法。"""


class EmbeddingAPIError(RuntimeError):
    """Embedding API 调用失败。"""


class EmbeddingResponseError(RuntimeError):
    """Embedding API 响应不符合预期。"""


@dataclass(frozen=True)
class EmbeddingBatch:
    matrix: np.ndarray
    tokens: int
    latency_ms: float


def normalize(vectors: np.ndarray, rows: int, dimension: int) -> np.ndarray:
    """校验形状、有限值和零范数后执行 L2 归一化。"""

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.shape != (rows, dimension):
        raise EmbeddingResponseError(
            f"Embedding 形状应为 ({rows}, {dimension})，实际为 {matrix.shape}"
        )
    if not np.isfinite(matrix).all():
        raise EmbeddingResponseError("Embedding 包含 NaN 或 Inf")
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1, keepdims=True)
    if (norms <= 0).any() or not np.isfinite(norms).all():
        raise EmbeddingResponseError("Embedding 存在零范数或非法范数")
    return (matrix / norms).astype(np.float32)


def _normalize_base_url(base_url: str) -> str:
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
        raise EmbeddingConfigurationError("DASHSCOPE_BASE_URL 必须是可信的阿里云 DashScope 地址")
    return base


class DashScopeEmbedder:
    """text-embedding-v4 的同步批量编码器。"""

    def __init__(
        self,
        client: httpx.Client,
        *,
        base_url: str,
        api_key: str,
        model: str = "text-embedding-v4",
        dimension: int = 1024,
        batch_size: int = 10,
        timeout: float = 45.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise EmbeddingConfigurationError("DASHSCOPE_API_KEY 未配置")
        if model != "text-embedding-v4":
            raise EmbeddingConfigurationError("当前阶段仅支持 text-embedding-v4")
        if dimension != 1024:
            raise EmbeddingConfigurationError("text-embedding-v4 当前要求 1024 维")
        if not 1 <= batch_size <= 10:
            raise EmbeddingConfigurationError("EMBEDDING_BATCH_SIZE 必须在 1 到 10 之间")
        if timeout <= 0:
            raise EmbeddingConfigurationError("Embedding 超时必须大于 0")
        if max_retries < 0:
            raise EmbeddingConfigurationError("Embedding 重试次数不能为负")

        base = _normalize_base_url(base_url)
        self.client = client
        self.endpoint = base + "/services/embeddings/text-embedding/text-embedding"
        self.api_key = api_key
        self.model = model
        self.dimension = dimension
        self.batch_size = batch_size
        self.timeout = timeout
        self.max_retries = max_retries

    @classmethod
    def from_settings(cls, client: httpx.Client, settings: Settings) -> DashScopeEmbedder:
        if settings.dashscope_api_key is None or not settings.dashscope_base_url:
            raise EmbeddingConfigurationError(
                "需要配置 DASHSCOPE_API_KEY 和 DASHSCOPE_BASE_URL"
            )
        return cls(
            client,
            base_url=settings.dashscope_base_url,
            api_key=settings.dashscope_api_key.get_secret_value(),
            model=settings.embedding_model,
            dimension=settings.embedding_dimension,
            batch_size=settings.embedding_batch_size,
        )

    def encode(
        self,
        texts: list[str],
        kind: str,
        *,
        request_control: RequestControl | None = None,
    ) -> EmbeddingBatch:
        """编码一批 document 或 query 文本。"""

        if request_control is not None:
            request_control.check()
        if kind not in {"document", "query"}:
            raise ValueError("kind 必须是 document 或 query")
        if not 1 <= len(texts) <= self.batch_size:
            raise ValueError(f"单次 Embedding 数量必须在 1 到 {self.batch_size} 之间")
        for text in texts:
            if not text.strip():
                raise ValueError("Embedding 输入不能为空")
            if len(text.encode("utf-8")) > MAX_INPUT_BYTES:
                raise ValueError(
                    f"Embedding 输入超过 {MAX_INPUT_BYTES} UTF-8 字节，禁止静默截断"
                )

        body = {
            "model": self.model,
            "input": {"texts": texts},
            "parameters": {
                "text_type": kind,
                "dimension": self.dimension,
                "output_type": "dense",
            },
        }
        started = time.perf_counter()
        response: httpx.Response | None = None
        last_error: str | None = None
        attempts = self.max_retries + 1

        for attempt in range(1, attempts + 1):
            if request_control is not None:
                request_control.check()
            timeout = (
                request_control.timeout_for(self.timeout)
                if request_control is not None
                else self.timeout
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
            except httpx.TransportError as error:
                last_error = type(error).__name__
                if request_control is not None:
                    request_control.check()
                if attempt < attempts:
                    wait_with_request_control(
                        request_control,
                        min(2 ** (attempt - 1), 8),
                    )
                    continue
                raise EmbeddingAPIError(
                    f"Embedding API 网络失败（{last_error}）"
                ) from None

            if request_control is not None:
                request_control.check()
            if response.is_success:
                break
            if response.status_code in RETRYABLE_STATUS and attempt < attempts:
                wait_with_request_control(
                    request_control,
                    min(2 ** (attempt - 1), 8),
                )
                continue
            request_id = response.headers.get("x-request-id", "unknown")
            raise EmbeddingAPIError(
                f"Embedding API HTTP {response.status_code}，request_id={request_id}"
            )
        else:
            raise EmbeddingAPIError(f"Embedding API 多次重试失败（{last_error}）")

        if response is None:
            raise EmbeddingAPIError("Embedding API 未返回响应")
        try:
            payload = response.json()
        except ValueError as error:
            raise EmbeddingResponseError("Embedding API 返回非 JSON 响应") from error
        if not isinstance(payload, dict):
            raise EmbeddingResponseError("Embedding API 响应不是对象")
        if payload.get("code"):
            raise EmbeddingResponseError("Embedding API 返回错误码")

        output = payload.get("output")
        if not isinstance(output, dict):
            raise EmbeddingResponseError("Embedding API 响应缺少 output")
        rows = output.get("embeddings")
        if not isinstance(rows, list):
            raise EmbeddingResponseError("Embedding API 响应缺少 embeddings")

        indexed: dict[int, list[float]] = {}
        for row in rows:
            if not isinstance(row, dict):
                raise EmbeddingResponseError("Embedding 响应行不是对象")
            index = row.get("text_index", row.get("index"))
            if type(index) is not int or index in indexed:
                raise EmbeddingResponseError("Embedding 响应索引非法或重复")
            vector = row.get("embedding")
            if not isinstance(vector, list):
                raise EmbeddingResponseError("Embedding 响应向量缺失")
            indexed[index] = vector
        if set(indexed) != set(range(len(texts))):
            raise EmbeddingResponseError("Embedding 响应索引与输入不匹配")

        matrix = normalize(
            [indexed[index] for index in range(len(texts))],
            len(texts),
            self.dimension,
        )
        usage = payload.get("usage")
        tokens = usage.get("total_tokens") if isinstance(usage, dict) else None
        if type(tokens) is not int or tokens < 0:
            raise EmbeddingResponseError("Embedding API token usage 非法")

        latency_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "Embedding 完成 model=%s kind=%s count=%d tokens=%d latency_ms=%.2f",
            self.model,
            kind,
            len(texts),
            tokens,
            latency_ms,
        )
        return EmbeddingBatch(matrix=matrix, tokens=tokens, latency_ms=latency_ms)
