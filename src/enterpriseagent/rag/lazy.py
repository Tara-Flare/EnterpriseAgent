"""按需初始化 RAG 组件，避免纯业务请求加载 Qdrant/jieba。"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx

from enterpriseagent.config import Settings
from enterpriseagent.events import EventSink
from enterpriseagent.llm import LLMClient
from enterpriseagent.rag.knowledge_sources import resolve_knowledge_strategies
from enterpriseagent.rag.pipeline import NaiveRAGPipeline
from enterpriseagent.rag.retrieval.bm25 import (
    BM25Retriever,
    load_chunks_from_jsonl,
)
from enterpriseagent.rag.retrieval.embedding import DashScopeEmbedder
from enterpriseagent.rag.retrieval.hybrid import HybridRetriever
from enterpriseagent.rag.retrieval.qdrant_index import QdrantVectorStore
from enterpriseagent.rag.retrieval.rerank import DashScopeReranker
from enterpriseagent.rag.schemas import RAGResult, RetrievalResult
from enterpriseagent.request_control import (
    RequestControl,
    call_with_request_control,
    check_request_control,
)
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import Role

logger = logging.getLogger(__name__)


class LazyRAGPipeline:
    """首次知识检索时才初始化 Qdrant、Embedding、jieba 与 Reranker。"""

    def __init__(
        self,
        *,
        settings: Settings,
        http_client: httpx.Client,
        llm_client: LLMClient,
        chunk_files: dict[ChunkStrategy, Path | Sequence[Path]],
        top_k: int | None,
        no_reranker: bool,
        docling_chunk_files: Sequence[Path] | None = None,
    ) -> None:
        self.settings = settings
        self.http_client = http_client
        self.llm_client = llm_client
        self.chunk_files = chunk_files
        self.docling_chunk_files = (
            tuple(Path(path) for path in docling_chunk_files)
            if docling_chunk_files is not None
            else None
        )
        self.top_k = top_k
        self.no_reranker = no_reranker
        self.pipeline: NaiveRAGPipeline | None = None
        self.init_ms = 0.0
        self._pending_init_ms = 0.0
        # 仅记录本类内部创建的 Qdrant Store；共享 http_client/llm_client 由外部持有。
        self._stores: list[QdrantVectorStore] = []
        self._closed = False

    @property
    def closed(self) -> bool:
        """是否已关闭；未初始化时关闭不会触发懒加载。"""

        return self._closed

    @staticmethod
    def _safe_close_store(store: Any) -> None:
        close = getattr(store, "close", None)
        if not callable(close):
            return
        try:
            close()
        except Exception as error:  # noqa: BLE001 - 单个 Store 关闭失败不得阻止其他释放
            logger.warning(
                "RAG Qdrant Store 关闭失败 category=%s",
                type(error).__name__,
            )

    def close(self) -> None:
        """幂等关闭已创建的 Qdrant Store；不会触发懒加载，也不会关闭共享客户端。"""

        if self._closed:
            return
        self._closed = True
        stores = list(self._stores)
        pipeline = self.pipeline
        for candidate in (
            getattr(pipeline, "store", None) if pipeline is not None else None,
            getattr(
                getattr(pipeline, "hybrid_retriever", None),
                "store",
                None,
            )
            if pipeline is not None
            else None,
        ):
            if candidate is not None and all(candidate is not item for item in stores):
                stores.append(candidate)
        for store in reversed(stores):
            self._safe_close_store(store)
        self._stores.clear()
        self.pipeline = None
        logger.debug("LazyRAGPipeline 已关闭")

    @staticmethod
    def _load_chunks(path: Path) -> list[Chunk]:
        return load_chunks_from_jsonl([path])

    @staticmethod
    def _normalize_paths(value: Path | Sequence[Path]) -> list[Path]:
        if isinstance(value, (str, Path)):
            return [Path(value)]
        return [Path(item) for item in value]

    def _docling_paths(self) -> list[Path]:
        if self.docling_chunk_files is not None:
            return list(self.docling_chunk_files)
        value = self.chunk_files.get(ChunkStrategy.DOCLING_HYBRID)
        if value is None:
            return []
        return self._normalize_paths(value)

    def _build(self) -> NaiveRAGPipeline:
        if self._closed:
            raise RuntimeError("LazyRAGPipeline 已关闭，不能继续初始化")
        started = perf_counter()
        created_stores: list[QdrantVectorStore] = []
        try:
            embedder = DashScopeEmbedder.from_settings(self.http_client, self.settings)
            store = QdrantVectorStore(self.settings)
            created_stores.append(store)
            bm25_by_strategy: dict[ChunkStrategy, BM25Retriever] = {}
            for strategy, value in self.chunk_files.items():
                if strategy == ChunkStrategy.DOCLING_HYBRID:
                    continue
                bm25_by_strategy[strategy] = BM25Retriever.from_jsonl_files(
                    self._normalize_paths(value),
                    expected_strategy=strategy,
                )
            source_strategies = resolve_knowledge_strategies(
                getattr(self.settings, "knowledge_source", "markdown")
            )
            needs_docling = (
                ChunkStrategy.DOCLING_HYBRID in source_strategies
                or ChunkStrategy.DOCLING_HYBRID in self.chunk_files
            )
            if needs_docling:
                docling_paths = self._docling_paths()
                if not docling_paths:
                    raise ValueError("缺少 Docling Chunk 文件配置")
                bm25_by_strategy[ChunkStrategy.DOCLING_HYBRID] = (
                    BM25Retriever.from_jsonl_files(
                        docling_paths,
                        expected_strategy=ChunkStrategy.DOCLING_HYBRID,
                    )
                )
            reranker = (
                None
                if self.no_reranker
                else DashScopeReranker(self.http_client, self.settings)
            )
            hybrid = HybridRetriever(
                store=store,
                bm25_by_strategy=bm25_by_strategy,
                settings=self.settings,
                reranker=reranker,
            )
            pipeline = NaiveRAGPipeline(
                settings=self.settings,
                embedder=embedder,
                store=store,
                llm_client=self.llm_client,
                hybrid_retriever=hybrid,
                top_k=self.top_k,
            )
        except Exception:
            for created_store in reversed(created_stores):
                self._safe_close_store(created_store)
            raise
        self._stores.extend(created_stores)
        self.pipeline = pipeline
        self.init_ms = (perf_counter() - started) * 1000
        self._pending_init_ms = self.init_ms
        return self.pipeline

    def take_init_ms(self) -> float:
        """取出本次请求新发生的初始化耗时；预热请求返回 0。"""

        init_ms = self._pending_init_ms
        self._pending_init_ms = 0.0
        return init_ms

    def answer(
        self,
        question: str,
        role: Role | str,
        *,
        request_control: RequestControl | None = None,
        event_sink: EventSink | None = None,
        **kwargs: Any,
    ) -> RAGResult:
        check_request_control(request_control)
        pipeline = self.pipeline or self._build()
        check_request_control(request_control)
        return call_with_request_control(
            pipeline.answer,
            question,
            role,
            request_control=request_control,
            event_sink=event_sink,
            **kwargs,
        )

    def retrieve(
        self,
        query: str,
        role: Role | str,
        *,
        request_control: RequestControl | None = None,
        event_sink: EventSink | None = None,
        **kwargs: Any,
    ) -> RetrievalResult:
        check_request_control(request_control)
        pipeline = self.pipeline or self._build()
        check_request_control(request_control)
        return call_with_request_control(
            pipeline.retrieve,
            query,
            role,
            request_control=request_control,
            event_sink=event_sink,
            **kwargs,
        )
