"""DashScope Embedding 适配器测试。"""

from __future__ import annotations

import json

import httpx
import numpy as np
import pytest

from enterpriseagent.config import Settings
from enterpriseagent.rag.retrieval.embedding import (
    DashScopeEmbedder,
    EmbeddingAPIError,
    EmbeddingResponseError,
)


def settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key="sk-test",
        llm_base_url="https://api.example.com",
        llm_model="test-model",
    )


def make_embedder(client: httpx.Client) -> DashScopeEmbedder:
    return DashScopeEmbedder(
        client,
        base_url="https://example.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        api_key="fake-key",
        model="text-embedding-v4",
        dimension=1024,
        batch_size=10,
    )


def vector(index: int) -> list[float]:
    values = [0.0] * 1024
    values[index] = 1.0
    return values


def test_document_and_query_request_and_normalization() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body["parameters"]["text_type"])
        assert request.url.path.endswith(
            "/services/embeddings/text-embedding/text-embedding"
        )
        return httpx.Response(
            200,
            json={
                "output": {
                    "embeddings": [
                        {"text_index": 1, "embedding": vector(1)},
                        {"text_index": 0, "embedding": vector(0)},
                    ]
                },
                "usage": {"total_tokens": 7},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = make_embedder(client)
        for kind in ("document", "query"):
            batch = embedder.encode(["文本一", "文本二"], kind)
            assert batch.matrix.shape == (2, 1024)
            assert batch.matrix.dtype == np.float32
            assert batch.tokens == 7
            assert batch.latency_ms >= 0
            assert np.isfinite(batch.matrix).all()
            np.testing.assert_allclose(
                np.linalg.norm(batch.matrix, axis=1),
                np.ones(2),
                rtol=1e-6,
            )
    assert seen == ["document", "query"]


def test_response_index_must_match_input() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "output": {
                    "embeddings": [{"text_index": 0, "embedding": vector(0)}]
                },
                "usage": {"total_tokens": 1},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = make_embedder(client)
        with pytest.raises(EmbeddingResponseError):
            embedder.encode(["a", "b"], "document")


@pytest.mark.parametrize(
    "embedding",
    [
        [0.0] * 1024,
        [float("nan")] + [0.0] * 1023,
        [float("inf")] + [0.0] * 1023,
    ],
)
def test_invalid_vectors_rejected(embedding: list[float]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = {
            "output": {"embeddings": [{"text_index": 0, "embedding": embedding}]},
            "usage": {"total_tokens": 1},
        }
        return httpx.Response(200, content=json.dumps(payload).encode("utf-8"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = make_embedder(client)
        with pytest.raises(EmbeddingResponseError):
            embedder.encode(["a"], "document")


def test_oversized_input_is_not_silently_truncated() -> None:
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200))) as client:
        embedder = make_embedder(client)
        with pytest.raises(ValueError, match="禁止静默截断"):
            embedder.encode(["a" * 8001], "document")


def test_authentication_error_is_not_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = make_embedder(client)
        with pytest.raises(EmbeddingAPIError, match="401"):
            embedder.encode(["a"], "document")
    assert calls == 1


def test_missing_dashscope_settings_rejected() -> None:
    with httpx.Client() as client, pytest.raises(Exception, match="DASHSCOPE"):
        DashScopeEmbedder.from_settings(client, settings())
