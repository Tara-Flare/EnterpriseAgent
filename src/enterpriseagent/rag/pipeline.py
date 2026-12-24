"""Naive RAG：Dense Retrieval + Context + LLM + 引用校验。"""

from __future__ import annotations

import time
from collections.abc import Sequence

from enterpriseagent.config import Settings
from enterpriseagent.events import EventSink, EventType, emit_event
from enterpriseagent.llm import LLMClient
from enterpriseagent.rag.citations import resolve_citations
from enterpriseagent.rag.context import build_context
from enterpriseagent.rag.knowledge_sources import (
    parse_document_ids,
    parse_source_file_ids,
    parse_source_formats,
    resolve_retrieval_strategies,
)
from enterpriseagent.rag.prompt import build_messages
from enterpriseagent.rag.retrieval.embedding import DashScopeEmbedder
from enterpriseagent.rag.retrieval.evidence_dedup import (
    deduplicate_evidence_candidates,
)
from enterpriseagent.rag.retrieval.hybrid import HybridResult, HybridRetriever
from enterpriseagent.rag.retrieval.qdrant_index import DenseHit, QdrantVectorStore
from enterpriseagent.rag.schemas import GroundedAnswer, RAGResult, RetrievalResult
from enterpriseagent.request_control import (
    RequestControl,
    RequestControlError,
    call_with_request_control,
    check_request_control,
)
from enterpriseagent.schemas.chunk import ChunkStrategy
from enterpriseagent.schemas.company import Role
from enterpriseagent.schemas.document import DocumentStatus
from enterpriseagent.schemas.llm import StructuredLLMResponse

INSUFFICIENT_ANSWER = "无法根据现有企业知识库中的授权资料回答该问题。"


class NaiveRAGPipeline:
    """最小可运行的企业知识库 Naive RAG。"""

    def __init__(
        self,
        *,
        settings: Settings,
        embedder: DashScopeEmbedder,
        store: QdrantVectorStore,
        llm_client: LLMClient,
        hybrid_retriever: HybridRetriever | None = None,
        top_k: int | None = None,
        max_context_chars: int | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.llm_client = llm_client
        self.hybrid_retriever = hybrid_retriever
        self.top_k = top_k if top_k is not None else settings.final_top_k
        self.max_context_chars = (
            max_context_chars
            if max_context_chars is not None
            else settings.rag_max_context_chars
        )

    def _dense_search_multi(
        self,
        strategies: tuple[ChunkStrategy, ...],
        query_vector,
        user_role: Role,
        limit: int,
        request_control: RequestControl | None = None,
    ) -> tuple[list[DenseHit], dict[str, object]]:
        raw_hits: list[DenseHit] = []
        for strategy in strategies:
            check_request_control(request_control)
            raw_hits.extend(
                call_with_request_control(
                    self.store.search,
                    strategy,
                    query_vector,
                    user_role,
                    top_k=limit,
                    request_control=request_control,
                )
            )
        check_request_control(request_control)
        candidates = [
            (hit.chunk, hit.score)
            for hit in raw_hits
            if hit.chunk.status == DocumentStatus.ACTIVE
            and user_role in hit.chunk.allowed_roles
        ]
        deduplicated, removed = deduplicate_evidence_candidates(candidates)
        hits = [
            DenseHit(chunk=chunk, score=score)
            for chunk, score in deduplicated[:limit]
        ]
        details: dict[str, object] = {
            "knowledge_source": getattr(
                self.settings,
                "knowledge_source",
                "markdown",
            ),
            "strategies": [strategy.value for strategy in strategies],
            "candidate_counts": {
                "dense": len(raw_hits),
                "after_dedup": len(deduplicated),
                "deduplicated": removed,
            },
        }
        return hits, details

    def _base_result(
        self,
        *,
        question: str,
        role: Role,
        strategy: ChunkStrategy,
        status: str,
        latencies: dict[str, float],
        token_usage: dict[str, int],
        retrieved: list[DenseHit] | None = None,
        answer: str = "",
        citations=None,
        retrieval_details: dict[str, object] | None = None,
        error: str | None = None,
    ) -> RAGResult:
        hits = retrieved or []
        return RAGResult(
            status=status,
            question=question,
            role=role,
            strategy=strategy,
            answer=answer,
            retrieved=[hit.chunk for hit in hits],
            scores={hit.chunk.chunk_id: hit.score for hit in hits},
            citations=citations or [],
            token_usage=token_usage,
            latencies_ms=latencies,
            retrieval_details=retrieval_details,
            error=error,
        )

    def retrieve(
        self,
        query: str,
        role: Role | str,
        *,
        strategy: ChunkStrategy | str | Sequence[ChunkStrategy | str] | None = None,
        top_k: int | None = None,
        mode: str = "naive",
        request_control: RequestControl | None = None,
        event_sink: EventSink | None = None,
    ) -> RetrievalResult:
        """只执行 Embedding 与授权检索，不调用答案生成 LLM。"""

        check_request_control(request_control)
        if mode not in {"naive", "advanced"}:
            raise ValueError("mode 必须是 naive 或 advanced")
        if mode == "advanced" and self.hybrid_retriever is None:
            raise ValueError("Advanced 模式需要 HybridRetriever")
        if not query.strip():
            raise ValueError("query 不能为空")
        user_role = Role(role)
        strategies = resolve_retrieval_strategies(
            strategy,
            default_source=getattr(self.settings, "knowledge_source", "markdown"),
        )
        chunk_strategy = strategies[0]
        limit = top_k if top_k is not None else self.top_k
        if limit < 1:
            raise ValueError("top_k 必须大于 0")

        latencies: dict[str, float] = {}
        token_usage: dict[str, int] = {}
        token_usage_available: dict[str, bool] = {}
        retrieval_details: dict[str, object] | None = None
        started = time.perf_counter()
        emit_event(
            event_sink,
            EventType.RETRIEVAL_STARTED,
            {"mode": mode, "top_k": limit},
        )
        try:
            check_request_control(request_control)
            embed_started = time.perf_counter()
            query_batch = call_with_request_control(
                self.embedder.encode,
                [query],
                "query",
                request_control=request_control,
            )
            check_request_control(request_control)
            latencies["query_embedding_ms"] = round(
                1000 * (time.perf_counter() - embed_started), 3
            )
            token_usage["query_embedding"] = query_batch.tokens
            token_usage_available["query_embedding"] = True

            retrieval_started = time.perf_counter()
            check_request_control(request_control)
            if mode == "advanced":
                hybrid_strategy: ChunkStrategy | tuple[ChunkStrategy, ...] = (
                    chunk_strategy if len(strategies) == 1 else strategies
                )
                hybrid_result: HybridResult = call_with_request_control(
                    self.hybrid_retriever.search,
                    query,
                    query_batch.matrix[0],
                    user_role,
                    hybrid_strategy,
                    final_top_k=limit,
                    request_control=request_control,
                    event_sink=event_sink,
                )
                check_request_control(request_control)
                hits = hybrid_result.hits
                retrieval_details = hybrid_result.to_dict()
                if len(strategies) > 1:
                    retrieval_details["knowledge_source"] = getattr(
                        self.settings,
                        "knowledge_source",
                        "markdown",
                    )
                if hybrid_result.rerank_token_usage:
                    rerank_total = hybrid_result.rerank_token_usage.get("total")
                    if isinstance(rerank_total, int):
                        token_usage["rerank"] = rerank_total
                if hybrid_result.rerank_used or hybrid_result.rerank_attempts > 0:
                    token_usage_available["rerank"] = "rerank" in token_usage
            elif len(strategies) == 1:
                hits = call_with_request_control(
                    self.store.search,
                    chunk_strategy,
                    query_batch.matrix[0],
                    user_role,
                    top_k=limit,
                    request_control=request_control,
                )
                check_request_control(request_control)
            else:
                hits, retrieval_details = self._dense_search_multi(
                    strategies,
                    query_batch.matrix[0],
                    user_role,
                    limit,
                    request_control=request_control,
                )
            document_ids = parse_document_ids(
                getattr(self.settings, "retrieval_document_ids", "")
            )
            source_formats = parse_source_formats(
                getattr(self.settings, "retrieval_source_formats", "")
            )
            source_file_ids = parse_source_file_ids(
                getattr(self.settings, "retrieval_source_file_ids", "")
            )
            if document_ids:
                scope = set(document_ids)
                hits = [
                    hit for hit in hits if hit.chunk.document_id in scope
                ]
                if retrieval_details is None:
                    retrieval_details = {}
                retrieval_details["document_scope"] = list(document_ids)
            if source_formats:
                format_scope = set(source_formats)
                hits = [
                    hit
                    for hit in hits
                    if str(hit.chunk.source_format or "").lower()
                    in format_scope
                ]
                if retrieval_details is None:
                    retrieval_details = {}
                retrieval_details["source_formats"] = list(source_formats)
            if source_file_ids:
                file_scope = set(source_file_ids)
                hits = [
                    hit
                    for hit in hits
                    if str(hit.chunk.source_file_id or "") in file_scope
                ]
                if retrieval_details is None:
                    retrieval_details = {}
                retrieval_details["source_file_ids"] = list(source_file_ids)
            deduped_hits, deduplicated = deduplicate_evidence_candidates(
                [(hit.chunk, hit.score) for hit in hits]
            )
            if deduplicated:
                hits = [
                    DenseHit(chunk=chunk, score=score)
                    for chunk, score in deduped_hits
                ]
                if retrieval_details is None:
                    retrieval_details = {}
                candidate_counts = retrieval_details.get("candidate_counts")
                if isinstance(candidate_counts, dict):
                    previous = candidate_counts.get("deduplicated", 0)
                    candidate_counts["deduplicated"] = int(previous) + deduplicated
                else:
                    retrieval_details["deduplicated"] = deduplicated
            latencies["retrieval_ms"] = round(
                1000 * (time.perf_counter() - retrieval_started), 3
            )
            latencies["total_ms"] = round(
                1000 * (time.perf_counter() - started), 3
            )
            chunks = [hit.chunk for hit in hits]
            scores = {hit.chunk.chunk_id: hit.score for hit in hits}
            status = "success" if chunks else "insufficient_evidence"
            emit_event(
                event_sink,
                EventType.RETRIEVAL_FINISHED,
                {
                    "status": status,
                    "returned_count": len(chunks),
                    "rerank_status": (
                        retrieval_details.get("rerank_status")
                        if isinstance(retrieval_details, dict)
                        else None
                    ),
                    "elapsed_ms": latencies["total_ms"],
                },
            )
            return RetrievalResult(
                status=status,
                query=query,
                role=user_role,
                strategy=chunk_strategy,
                chunks=chunks,
                scores=scores,
                retrieval_details=retrieval_details,
                token_usage=token_usage,
                token_usage_available=token_usage_available,
                latencies_ms=latencies,
            )
        except RequestControlError as error:
            emit_event(
                event_sink,
                EventType.RETRIEVAL_FINISHED,
                {
                    "status": error.code,
                    "returned_count": 0,
                    "elapsed_ms": round(
                        1000 * (time.perf_counter() - started), 3
                    ),
                    "error_category": error.code,
                },
            )
            raise
        except Exception as error:  # noqa: BLE001 - 检索系统错误显式返回
            latencies["total_ms"] = round(
                1000 * (time.perf_counter() - started), 3
            )
            emit_event(
                event_sink,
                EventType.RETRIEVAL_FINISHED,
                {
                    "status": "error",
                    "returned_count": 0,
                    "elapsed_ms": latencies["total_ms"],
                    "error_category": type(error).__name__,
                },
            )
            return RetrievalResult(
                status="error",
                query=query,
                role=user_role,
                strategy=chunk_strategy,
                retrieval_details=retrieval_details,
                token_usage=token_usage,
                token_usage_available=token_usage_available,
                latencies_ms=latencies,
                error=f"{type(error).__name__}: {str(error)[:300]}",
            )

    def answer(
        self,
        question: str,
        role: Role | str,
        *,
        strategy: ChunkStrategy | str | Sequence[ChunkStrategy | str] | None = None,
        top_k: int | None = None,
        mode: str = "naive",
        request_control: RequestControl | None = None,
        event_sink: EventSink | None = None,
    ) -> RAGResult:
        check_request_control(request_control)
        if mode not in {"naive", "advanced"}:
            raise ValueError("mode 必须是 naive 或 advanced")
        if mode == "advanced" and self.hybrid_retriever is None:
            raise ValueError("Advanced 模式需要 HybridRetriever")
        if not question.strip():
            raise ValueError("问题不能为空")
        user_role = Role(role)
        strategies = resolve_retrieval_strategies(
            strategy,
            default_source=getattr(self.settings, "knowledge_source", "markdown"),
        )
        chunk_strategy = strategies[0]
        limit = top_k if top_k is not None else self.top_k
        if limit < 1:
            raise ValueError("top_k 必须大于 0")

        started = time.perf_counter()
        retrieval = self.retrieve(
            question,
            user_role,
            strategy=strategies,
            top_k=limit,
            mode=mode,
            request_control=request_control,
            event_sink=event_sink,
        )
        latencies: dict[str, float] = dict(retrieval.latencies_ms)
        token_usage: dict[str, int] = dict(retrieval.token_usage)
        retrieval_details = retrieval.retrieval_details
        retrieved = [
            DenseHit(
                chunk=chunk,
                score=retrieval.scores.get(chunk.chunk_id, 0.0),
            )
            for chunk in retrieval.chunks
        ]

        try:
            check_request_control(request_control)
            if retrieval.status == "error":
                latencies["total_ms"] = round(
                    1000 * (time.perf_counter() - started), 3
                )
                return self._base_result(
                    question=question,
                    role=user_role,
                    strategy=chunk_strategy,
                    status="error",
                    latencies=latencies,
                    token_usage=token_usage,
                    retrieval_details=retrieval_details,
                    error=retrieval.error,
                )
            if retrieval.status == "insufficient_evidence":
                latencies["total_ms"] = round(
                    1000 * (time.perf_counter() - started), 3
                )
                return self._base_result(
                    question=question,
                    role=user_role,
                    strategy=chunk_strategy,
                    status="insufficient_evidence",
                    latencies=latencies,
                    token_usage=token_usage,
                    retrieval_details=retrieval_details,
                    answer=INSUFFICIENT_ANSWER,
                )

            check_request_control(request_control)
            context_started = time.perf_counter()
            context = build_context(
                [hit.chunk for hit in retrieved],
                max_chars=self.max_context_chars,
            )
            latencies["context_ms"] = round(
                1000 * (time.perf_counter() - context_started), 3
            )
            check_request_control(request_control)
            if context.empty:
                latencies["total_ms"] = round(
                    1000 * (time.perf_counter() - started), 3
                )
                return self._base_result(
                    question=question,
                    role=user_role,
                    strategy=chunk_strategy,
                    status="insufficient_evidence",
                    latencies=latencies,
                    token_usage=token_usage,
                    retrieval_details=retrieval_details,
                    retrieved=retrieved,
                    answer=INSUFFICIENT_ANSWER,
                )

            messages = build_messages(question, user_role, context.text)
            check_request_control(request_control)
            emit_event(event_sink, EventType.ANSWER_STARTED, {"path": "rag"})
            llm_started = time.perf_counter()
            response: StructuredLLMResponse[GroundedAnswer] = (
                call_with_request_control(
                    self.llm_client.structured_chat,
                    messages,
                    GroundedAnswer,
                    temperature=0.0,
                    request_control=request_control,
                )
            )
            check_request_control(request_control)
            latencies["llm_ms"] = round(
                1000 * (time.perf_counter() - llm_started), 3
            )
            if response.usage.usage_available:
                token_usage["llm_prompt"] = response.usage.prompt_tokens
                token_usage["llm_completion"] = response.usage.completion_tokens
                token_usage["llm_total"] = response.usage.total_tokens

            resolution = resolve_citations(
                response.data.citations,
                context,
                user_role,
            )
            if resolution.invalid:
                latencies["total_ms"] = round(
                    1000 * (time.perf_counter() - started), 3
                )
                return self._base_result(
                    question=question,
                    role=user_role,
                    strategy=chunk_strategy,
                    status="error",
                    latencies=latencies,
                    token_usage=token_usage,
                    retrieval_details=retrieval_details,
                    retrieved=retrieved,
                    answer=response.data.answer,
                    error="引用校验失败：存在未知或越权引用标签",
                )

            if response.data.answerable:
                if not resolution.citations:
                    latencies["total_ms"] = round(
                        1000 * (time.perf_counter() - started), 3
                    )
                    return self._base_result(
                        question=question,
                        role=user_role,
                        strategy=chunk_strategy,
                        status="error",
                        latencies=latencies,
                        token_usage=token_usage,
                        retrieval_details=retrieval_details,
                        retrieved=retrieved,
                        answer=response.data.answer,
                        error="回答声称可回答，但没有通过校验的引用",
                    )
                status = "success"
            else:
                if response.data.citations:
                    latencies["total_ms"] = round(
                        1000 * (time.perf_counter() - started), 3
                    )
                    return self._base_result(
                        question=question,
                        role=user_role,
                        strategy=chunk_strategy,
                        status="error",
                        latencies=latencies,
                        token_usage=token_usage,
                        retrieval_details=retrieval_details,
                        retrieved=retrieved,
                        answer=response.data.answer,
                        error="回答标记为不可回答，但返回了引用",
                    )
                status = "insufficient_evidence"

            latencies["total_ms"] = round(
                1000 * (time.perf_counter() - started), 3
            )
            return self._base_result(
                question=question,
                role=user_role,
                strategy=chunk_strategy,
                status=status,
                latencies=latencies,
                token_usage=token_usage,
                retrieval_details=retrieval_details,
                retrieved=retrieved,
                answer=response.data.answer,
                citations=resolution.citations,
            )
        except RequestControlError:
            raise
        except Exception as error:  # noqa: BLE001 - 系统错误必须显式返回
            latencies["total_ms"] = round(
                1000 * (time.perf_counter() - started), 3
            )
            return self._base_result(
                question=question,
                role=user_role,
                strategy=chunk_strategy,
                status="error",
                latencies=latencies,
                token_usage=token_usage,
                retrieved=retrieved,
                retrieval_details=retrieval_details,
                error=f"{type(error).__name__}: {str(error)[:300]}",
            )
