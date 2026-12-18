"""按需初始化 RAG 组件，避免纯业务请求加载 Qdrant/jieba。"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import httpx

from enterpriseagent.config import Settings
from enterpriseagent.llm import LLMClient
from enterpriseagent.rag.pipeline import NaiveRAGPipeline
from enterpriseagent.rag.retrieval.bm25 import BM25Retriever
from enterpriseagent.rag.retrieval.embedding import DashScopeEmbedder
from enterpriseagent.rag.retrieval.hybrid import HybridRetriever
from enterpriseagent.rag.retrieval.qdrant_index import QdrantVectorStore
from enterpriseagent.rag.retrieval.rerank import DashScopeReranker
from enterpriseagent.rag.schemas import RAGResult, RetrievalResult
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import Role


class LazyRAGPipeline:
    """首次知识检索时才初始化 Qdrant、Embedding、jieba 与 Reranker。"""

    def __init__(
        self,
        *,
        settings: Settings,
        http_client: httpx.Client,
        llm_client: LLMClient,
        chunk_files: dict[ChunkStrategy, Path],
        top_k: int | None,
        no_reranker: bool,
    ) -> None:
        self.settings = settings
        self.http_client = http_client
        self.llm_client = llm_client
        self.chunk_files = chunk_files
        self.top_k = top_k
        self.no_reranker = no_reranker
        self.pipeline: NaiveRAGPipeline | None = None
        self.init_ms = 0.0
        self._pending_init_ms = 0.0

    @staticmethod
    def _load_chunks(path: Path) -> list[Chunk]:
        chunks: list[Chunk] = []
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    chunks.append(Chunk.model_validate_json(line))
        if not chunks:
            raise ValueError(f"Chunk 文件为空：{path}")
        return chunks

    def _build(self) -> NaiveRAGPipeline:
        started = perf_counter()
        embedder = DashScopeEmbedder.from_settings(self.http_client, self.settings)
        store = QdrantVectorStore(self.settings)
        bm25_by_strategy = {
            strategy: BM25Retriever(self._load_chunks(path))
            for strategy, path in self.chunk_files.items()
        }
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
        self.pipeline = NaiveRAGPipeline(
            settings=self.settings,
            embedder=embedder,
            store=store,
            llm_client=self.llm_client,
            hybrid_retriever=hybrid,
            top_k=self.top_k,
        )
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
        **kwargs: Any,
    ) -> RAGResult:
        pipeline = self.pipeline or self._build()
        return pipeline.answer(question, role, **kwargs)

    def retrieve(
        self,
        query: str,
        role: Role | str,
        **kwargs: Any,
    ) -> RetrievalResult:
        pipeline = self.pipeline or self._build()
        return pipeline.retrieve(query, role, **kwargs)
