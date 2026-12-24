"""P6.1A 资源生命周期与关闭语义测试。"""

from __future__ import annotations

import asyncio
import importlib
import logging
import threading
from typing import Any

import pytest

from enterpriseagent.api import service as service_module
from enterpriseagent.api.app import create_app
from enterpriseagent.api.dependencies import ApiAuthConfig
from enterpriseagent.api.service import ApiResources, ApiService, build_resources
from enterpriseagent.config import Settings
from enterpriseagent.llm import LLMClient
from enterpriseagent.llm import client as llm_module
from enterpriseagent.rag import lazy as lazy_module
from enterpriseagent.rag.lazy import LazyRAGPipeline
from enterpriseagent.rag.retrieval import qdrant_index as qdrant_module
from enterpriseagent.rag.retrieval.qdrant_index import QdrantVectorStore

app_module = importlib.import_module("enterpriseagent.api.app")


def make_settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key="sk-test",
        llm_base_url="https://api.example.com",
        llm_model="test-model",
        embedding_dimension=4,
        final_top_k=5,
    )


class CloseRecorder:
    """记录 close 调用次数，可模拟关闭异常。"""

    def __init__(self, *, error: Exception | None = None) -> None:
        self.close_calls = 0
        self.error = error

    def close(self) -> None:
        self.close_calls += 1
        if self.error is not None:
            raise self.error


class FakeEmbedder:
    pass


class FakeBM25:
    @classmethod
    def from_jsonl_files(cls, paths: Any, *, expected_strategy: Any = None) -> Any:
        _ = paths, expected_strategy
        return cls()


def make_lazy_pipeline(tmp_path: Any) -> LazyRAGPipeline:
    return LazyRAGPipeline(
        settings=make_settings().model_copy(update={"knowledge_source": "docling"}),
        http_client=object(),  # type: ignore[arg-type]
        llm_client=object(),  # type: ignore[arg-type]
        chunk_files={},
        docling_chunk_files=[tmp_path / "docling.jsonl"],
        top_k=3,
        no_reranker=True,
    )


def test_llm_client_close_closes_owned_client_once(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[Any] = []

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.close_calls = 0
            created.append(self)

        def close(self) -> None:
            self.close_calls += 1

    monkeypatch.setattr(llm_module, "OpenAI", FakeOpenAI)
    client = LLMClient(settings=make_settings())

    assert client.closed is False
    client.close()
    client.close()

    assert client.closed is True
    assert len(created) == 1
    assert created[0].close_calls == 1


def test_llm_client_does_not_close_injected_client() -> None:
    injected = CloseRecorder()
    client = LLMClient(settings=make_settings(), client=injected)  # type: ignore[arg-type]

    client.close()
    client.close()

    assert client.closed is True
    assert injected.close_calls == 0


def test_llm_client_close_failure_is_logged_without_secret(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            _ = kwargs

        def close(self) -> None:
            raise RuntimeError("SECRET_CLOSE_DETAIL")

    monkeypatch.setattr(llm_module, "OpenAI", FailingOpenAI)
    client = LLMClient(settings=make_settings())

    with caplog.at_level(logging.WARNING):
        client.close()

    assert client.closed is True
    assert "LLM 客户端关闭失败" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "SECRET_CLOSE_DETAIL" not in caplog.text


def test_qdrant_store_close_closes_owned_client_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[Any] = []

    class FakeQdrantClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.close_calls = 0
            created.append(self)

        def close(self) -> None:
            self.close_calls += 1

    monkeypatch.setattr(qdrant_module, "QdrantClient", FakeQdrantClient)
    store = QdrantVectorStore(make_settings())

    assert store.closed is False
    store.close()
    store.close()

    assert store.closed is True
    assert len(created) == 1
    assert created[0].close_calls == 1


def test_qdrant_store_does_not_close_injected_client() -> None:
    injected = CloseRecorder()
    store = QdrantVectorStore(
        make_settings(),
        client=injected,  # type: ignore[arg-type]
    )

    store.close()
    store.close()

    assert store.closed is True
    assert injected.close_calls == 0


def test_qdrant_store_close_failure_is_logged_without_secret(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingQdrantClient:
        def __init__(self, **kwargs: Any) -> None:
            _ = kwargs

        def close(self) -> None:
            raise RuntimeError("SECRET_QDRANT_CLOSE_DETAIL")

    monkeypatch.setattr(qdrant_module, "QdrantClient", FailingQdrantClient)
    store = QdrantVectorStore(make_settings())

    with caplog.at_level(logging.WARNING):
        store.close()

    assert store.closed is True
    assert "Qdrant 客户端关闭失败" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "SECRET_QDRANT_CLOSE_DETAIL" not in caplog.text


def test_lazy_rag_close_before_initialization_does_not_trigger_lazy_load(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory_calls: list[Any] = []

    def fail_if_called(settings: Any) -> Any:
        factory_calls.append(settings)
        raise AssertionError("close 不应触发 Qdrant 初始化")

    monkeypatch.setattr(lazy_module, "QdrantVectorStore", fail_if_called)
    lazy = make_lazy_pipeline(tmp_path)

    lazy.close()
    lazy.close()

    assert lazy.closed is True
    assert lazy.pipeline is None
    assert factory_calls == []


def test_lazy_rag_close_does_not_close_shared_http_or_llm_clients(
    tmp_path: Any,
) -> None:
    shared_http = CloseRecorder()
    shared_llm = CloseRecorder()
    lazy = LazyRAGPipeline(
        settings=make_settings().model_copy(update={"knowledge_source": "docling"}),
        http_client=shared_http,  # type: ignore[arg-type]
        llm_client=shared_llm,  # type: ignore[arg-type]
        chunk_files={},
        docling_chunk_files=[tmp_path / "docling.jsonl"],
        top_k=3,
        no_reranker=True,
    )

    lazy.close()

    assert lazy.closed is True
    assert shared_http.close_calls == 0
    assert shared_llm.close_calls == 0


def test_lazy_rag_close_releases_all_created_stores_and_is_idempotent(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores: list[CloseRecorder] = []

    def make_store(settings: Any) -> CloseRecorder:
        _ = settings
        store = CloseRecorder()
        stores.append(store)
        return store

    monkeypatch.setattr(lazy_module, "QdrantVectorStore", make_store)
    monkeypatch.setattr(
        lazy_module.DashScopeEmbedder,
        "from_settings",
        classmethod(lambda cls, client, settings: FakeEmbedder()),
    )
    monkeypatch.setattr(lazy_module, "BM25Retriever", FakeBM25)
    lazy = make_lazy_pipeline(tmp_path)

    lazy._build()
    lazy.pipeline = None  # type: ignore[assignment]
    lazy._build()

    assert len(stores) == 2
    lazy.close()
    lazy.close()

    assert lazy.closed is True
    assert lazy.pipeline is None
    assert [store.close_calls for store in stores] == [1, 1]


def test_lazy_rag_build_failure_closes_created_store_and_allows_no_double_close(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = CloseRecorder()

    class FailingBM25:
        @classmethod
        def from_jsonl_files(
            cls,
            paths: Any,
            *,
            expected_strategy: Any = None,
        ) -> Any:
            _ = paths, expected_strategy
            raise RuntimeError("bm25 init failed")

    monkeypatch.setattr(lazy_module, "QdrantVectorStore", lambda settings: store)
    monkeypatch.setattr(
        lazy_module.DashScopeEmbedder,
        "from_settings",
        classmethod(lambda cls, client, settings: FakeEmbedder()),
    )
    monkeypatch.setattr(lazy_module, "BM25Retriever", FailingBM25)
    lazy = make_lazy_pipeline(tmp_path)

    with pytest.raises(RuntimeError, match="bm25 init failed"):
        lazy._build()

    assert store.close_calls == 1
    assert lazy.pipeline is None
    lazy.close()
    assert store.close_calls == 1


def test_lazy_rag_close_isolates_store_close_failure(
    tmp_path: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    failing = CloseRecorder(error=RuntimeError("SECRET_STORE_CLOSE"))
    healthy = CloseRecorder()
    lazy = make_lazy_pipeline(tmp_path)
    lazy._stores.extend([failing, healthy])  # type: ignore[arg-type]

    with caplog.at_level(logging.WARNING):
        lazy.close()

    assert failing.close_calls == 1
    assert healthy.close_calls == 1
    assert "RAG Qdrant Store 关闭失败" in caplog.text
    assert "SECRET_STORE_CLOSE" not in caplog.text


def test_api_resources_close_all_and_is_idempotent() -> None:
    resources = [
        CloseRecorder() for _ in range(6)
    ]
    lazy_rag, llm_client, http_client, execution_repo, session_repo, checkpointer = resources
    api_resources = ApiResources(
        settings=make_settings(),
        http_client=http_client,  # type: ignore[arg-type]
        llm_client=llm_client,  # type: ignore[arg-type]
        lazy_rag=lazy_rag,  # type: ignore[arg-type]
        rag_init_lock=threading.Lock(),
        checkpointer=checkpointer,
        session_repository=session_repo,
        execution_repository=execution_repo,
    )

    api_resources.close()
    api_resources.close()

    assert [item.close_calls for item in resources] == [1, 1, 1, 1, 1, 1]


def test_api_resources_close_isolates_exception_and_continues() -> None:
    lazy_rag = CloseRecorder(error=RuntimeError("SECRET_LAZY_CLOSE"))
    llm_client = CloseRecorder()
    http_client = CloseRecorder()
    execution_repo = CloseRecorder()
    session_repo = CloseRecorder()
    checkpointer = CloseRecorder()
    api_resources = ApiResources(
        settings=make_settings(),
        http_client=http_client,  # type: ignore[arg-type]
        llm_client=llm_client,  # type: ignore[arg-type]
        lazy_rag=lazy_rag,  # type: ignore[arg-type]
        rag_init_lock=threading.Lock(),
        checkpointer=checkpointer,
        session_repository=session_repo,
        execution_repository=execution_repo,
    )

    api_resources.close()

    assert lazy_rag.close_calls == 1
    assert llm_client.close_calls == 1
    assert http_client.close_calls == 1
    assert execution_repo.close_calls == 1
    assert session_repo.close_calls == 1
    assert checkpointer.close_calls == 1


def test_api_resources_respects_ownership_flags_and_deduplicates_shared_object() -> None:
    shared = CloseRecorder()
    unowned = CloseRecorder()
    api_resources = ApiResources(
        settings=make_settings(),
        http_client=shared,  # type: ignore[arg-type]
        llm_client=shared,  # type: ignore[arg-type]
        lazy_rag=unowned,  # type: ignore[arg-type]
        rag_init_lock=threading.Lock(),
        owns_lazy_rag=False,
    )

    api_resources.close()

    assert shared.close_calls == 1
    assert unowned.close_calls == 0


def test_build_resources_failure_cleans_partial_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpointer = CloseRecorder()
    session_repo = CloseRecorder()
    execution_repo = CloseRecorder()
    http_client = CloseRecorder()
    llm_client = CloseRecorder()

    monkeypatch.setattr(
        service_module,
        "open_agent_checkpointer",
        lambda settings: checkpointer,
    )
    monkeypatch.setattr(
        service_module,
        "open_session_repository",
        lambda settings: session_repo,
    )
    monkeypatch.setattr(
        service_module,
        "open_execution_repository",
        lambda settings: execution_repo,
    )
    monkeypatch.setattr(
        service_module.httpx,
        "Client",
        lambda: http_client,
    )
    monkeypatch.setattr(
        service_module,
        "LLMClient",
        lambda settings: llm_client,
    )

    def fail_lazy(**kwargs: Any) -> Any:
        _ = kwargs
        raise RuntimeError("lazy init failed")

    monkeypatch.setattr(service_module, "LazyRAGPipeline", fail_lazy)

    with pytest.raises(RuntimeError, match="lazy init failed"):
        build_resources(make_settings())

    assert checkpointer.close_calls == 1
    assert session_repo.close_calls == 1
    assert execution_repo.close_calls == 1
    assert http_client.close_calls == 1
    assert llm_client.close_calls == 1


def test_build_resources_failure_isolates_cleanup_exception(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    checkpointer = CloseRecorder()
    session_repo = CloseRecorder()
    execution_repo = CloseRecorder()
    http_client = CloseRecorder(error=RuntimeError("SECRET_HTTP_CLOSE"))
    llm_client = CloseRecorder()

    monkeypatch.setattr(
        service_module,
        "open_agent_checkpointer",
        lambda settings: checkpointer,
    )
    monkeypatch.setattr(
        service_module,
        "open_session_repository",
        lambda settings: session_repo,
    )
    monkeypatch.setattr(
        service_module,
        "open_execution_repository",
        lambda settings: execution_repo,
    )
    monkeypatch.setattr(
        service_module.httpx,
        "Client",
        lambda: http_client,
    )
    monkeypatch.setattr(
        service_module,
        "LLMClient",
        lambda settings: llm_client,
    )

    def fail_lazy(**kwargs: Any) -> Any:
        _ = kwargs
        raise RuntimeError("lazy init failed")

    monkeypatch.setattr(service_module, "LazyRAGPipeline", fail_lazy)

    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(RuntimeError, match="lazy init failed"),
    ):
        build_resources(make_settings())

    assert checkpointer.close_calls == 1
    assert session_repo.close_calls == 1
    assert execution_repo.close_calls == 1
    assert http_client.close_calls == 1
    assert llm_client.close_calls == 1
    assert "resource_close_failed resource=http_client" in caplog.text
    assert "SECRET_HTTP_CLOSE" not in caplog.text


class FakeLifespanResources:
    def __init__(self) -> None:
        self.settings = make_settings()
        self.session_repository = None
        self.execution_repository = None
        self.checkpointer = None
        self.execution_node_hook = None
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1


AUTH = ApiAuthConfig({"token-e0002": "E0002"})


def test_lifespan_normal_exit_closes_service_resources() -> None:
    resources = FakeLifespanResources()
    app = create_app(
        settings=resources.settings,
        auth_config=AUTH,
        resources=resources,  # type: ignore[arg-type]
    )

    async def run() -> None:
        async with app.router.lifespan_context(app):
            pass

    asyncio.run(run())
    assert resources.close_calls == 1


def test_lifespan_exception_exit_closes_service_resources() -> None:
    resources = FakeLifespanResources()
    app = create_app(
        settings=resources.settings,
        auth_config=AUTH,
        resources=resources,  # type: ignore[arg-type]
    )

    async def run() -> None:
        with pytest.raises(RuntimeError, match="lifespan boom"):
            async with app.router.lifespan_context(app):
                raise RuntimeError("lifespan boom")

    asyncio.run(run())
    assert resources.close_calls == 1


def test_lifespan_service_init_failure_closes_injected_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resources = FakeLifespanResources()

    class FailingService:
        def __init__(self, active_resources: Any) -> None:
            _ = active_resources
            raise RuntimeError("service init failed")

    monkeypatch.setattr(app_module, "ApiService", FailingService)
    app = create_app(
        settings=resources.settings,
        auth_config=AUTH,
        resources=resources,  # type: ignore[arg-type]
    )

    async def run() -> None:
        with pytest.raises(RuntimeError, match="service init failed"):
            async with app.router.lifespan_context(app):
                pass

    asyncio.run(run())
    assert resources.close_calls == 1


def test_api_service_close_isolates_clear_and_resource_failures(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingSessionManager:
        def clear(self) -> None:
            raise RuntimeError("SECRET_CLEAR")

    class FailingResources:
        settings = make_settings()
        session_repository = None
        execution_repository = None
        checkpointer = None
        execution_node_hook = None

        def close(self) -> None:
            raise RuntimeError("SECRET_RESOURCE_CLOSE")

    service = ApiService(
        FailingResources(),  # type: ignore[arg-type]
        session_manager=FailingSessionManager(),  # type: ignore[arg-type]
    )
    with caplog.at_level(logging.WARNING):
        service.close()

    assert "api_session_manager_close_failed" in caplog.text
    assert "api_resources_close_failed" in caplog.text
    assert "SECRET_CLEAR" not in caplog.text
    assert "SECRET_RESOURCE_CLOSE" not in caplog.text


def test_build_resources_real_memory_backend_closes_cleanly() -> None:
    resources = build_resources(
        make_settings().model_copy(
            update={"agent_checkpoint_backend": "memory"}
        )
    )
    try:
        assert resources.checkpointer is not None
    finally:
        resources.close()
    assert resources.checkpointer.closed is True
    assert resources.llm_client.closed is True
    assert resources.lazy_rag.closed is True
    # 重复关闭不应抛错或再次触发资源操作。
    resources.close()
