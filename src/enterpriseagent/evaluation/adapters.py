"""四种被测系统的统一适配器。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from enterpriseagent.agent.adaptive import (
    AdaptiveChatSession,
    run_adaptive,
)
from enterpriseagent.agent.agentic import run_agentic
from enterpriseagent.agent.graph import run_agent
from enterpriseagent.agent.nodes import AgentDependencies
from enterpriseagent.agent.session import ChatSession
from enterpriseagent.evaluation.schemas import (
    AdapterRunResult,
    AdapterTurnResult,
    RunInput,
)
from enterpriseagent.rag.pipeline import NaiveRAGPipeline
from enterpriseagent.rag.schemas import RAGResult
from enterpriseagent.schemas.agent import AgentResult
from enterpriseagent.schemas.chunk import ChunkStrategy
from enterpriseagent.tools.business import UserContext


class SystemAdapter(Protocol):
    def run(self, input: RunInput, user: UserContext) -> AdapterRunResult:
        """执行一个样本并返回真实系统输出。"""


class RAGAdapter:
    """Naive/Advanced RAG 适配器，只调用一次完整 RAG answer。"""

    def __init__(
        self,
        pipeline: NaiveRAGPipeline,
        *,
        mode: str,
        strategy: ChunkStrategy | str,
        top_k: int | None,
    ) -> None:
        self.pipeline = pipeline
        self.mode = mode
        self.strategy = strategy
        self.top_k = top_k

    def run(self, input: RunInput, user: UserContext) -> AdapterRunResult:
        result: RAGResult = self.pipeline.answer(
            input.question,
            user.role,
            strategy=self.strategy,
            top_k=self.top_k,
            mode=self.mode,
        )
        return AdapterRunResult(
            system_status=result.status,
            answer=result.answer,
            raw_result=result.model_dump(mode="json"),
            turns=[],
            error=result.error,
        )


class SingleAgentAdapter:
    def __init__(
        self,
        deps: AgentDependencies,
        *,
        runner: Callable[[str, AgentDependencies], AgentResult] = run_agent,
    ) -> None:
        self.deps = deps
        self.runner = runner

    def run(self, input: RunInput, user: UserContext) -> AdapterRunResult:
        result = self.runner(input.question, self.deps)
        return AdapterRunResult(
            system_status=result.status.value,
            answer=result.answer,
            raw_result=result.model_dump(mode="json"),
            turns=[],
            error=result.error,
        )


class AgenticAdapter:
    """Agentic 单轮使用 run_agentic；多轮为每个样本新建 ChatSession。"""

    def __init__(
        self,
        deps: AgentDependencies,
        *,
        runner: Callable[..., AgentResult] = run_agentic,
        session_factory: Callable[[AgentDependencies], ChatSession] = ChatSession,
    ) -> None:
        self.deps = deps
        self.runner = runner
        self.session_factory = session_factory

    def run(self, input: RunInput, user: UserContext) -> AdapterRunResult:
        if not input.user_messages:
            result = self.runner(input.question, self.deps)
            return AdapterRunResult(
                system_status=result.status.value,
                answer=result.answer,
                raw_result=result.model_dump(mode="json"),
                turns=[],
                error=result.error,
            )
        session = self.session_factory(self.deps)
        turns: list[AdapterTurnResult] = []
        final: AgentResult | None = None
        for user_message in input.user_messages:
            final = session.ask(user_message)
            turns.append(
                AdapterTurnResult(
                    user_message=user_message,
                    system_status=final.status.value,
                    answer=final.answer,
                    raw_result=final.model_dump(mode="json"),
                )
            )
        if final is None:
            raise ValueError("多轮输入没有 user 消息")
        return AdapterRunResult(
            system_status=final.status.value,
            answer=final.answer,
            raw_result=final.model_dump(mode="json"),
            turns=turns,
            error=final.error,
        )


class AdaptiveAdapter:
    """Adaptive Router 适配器：单轮直接路由，多轮每样本创建独立 AdaptiveChatSession。"""

    def __init__(
        self,
        deps: AgentDependencies,
        *,
        knowledge_mode: str = "naive",
        enable_evidence_termination: bool = False,
        enable_evidence_verifier: bool = False,
        enable_planning_optimization: bool = False,
        enable_context_resolution: bool = False,
        runner: Callable[..., AgentResult] = run_adaptive,
        session_factory: Callable[..., AdaptiveChatSession] = AdaptiveChatSession,
    ) -> None:
        self.deps = deps
        self.knowledge_mode = knowledge_mode
        self.enable_evidence_termination = enable_evidence_termination
        self.enable_evidence_verifier = enable_evidence_verifier
        self.enable_planning_optimization = enable_planning_optimization
        self.enable_context_resolution = enable_context_resolution
        self.runner = runner
        self.session_factory = session_factory

    def run(self, input: RunInput, user: UserContext) -> AdapterRunResult:
        extra_kwargs: dict[str, bool] = {}
        if self.enable_planning_optimization:
            extra_kwargs["enable_planning_optimization"] = True
        if self.enable_context_resolution:
            extra_kwargs["enable_context_resolution"] = True
        if not input.user_messages:
            result = self.runner(
                input.question,
                self.deps,
                knowledge_mode=self.knowledge_mode,
                enable_evidence_termination=self.enable_evidence_termination,
                enable_evidence_verifier=self.enable_evidence_verifier,
                **extra_kwargs,
            )
            return AdapterRunResult(
                system_status=result.status.value,
                answer=result.answer,
                raw_result=result.model_dump(mode="json"),
                turns=[],
                error=result.error,
            )
        session = self.session_factory(
            self.deps,
            knowledge_mode=self.knowledge_mode,
            enable_evidence_termination=self.enable_evidence_termination,
            enable_evidence_verifier=self.enable_evidence_verifier,
            **extra_kwargs,
        )
        turns: list[AdapterTurnResult] = []
        final: AgentResult | None = None
        for user_message in input.user_messages:
            final = session.ask(user_message)
            turns.append(
                AdapterTurnResult(
                    user_message=user_message,
                    system_status=final.status.value,
                    answer=final.answer,
                    raw_result=final.model_dump(mode="json"),
                )
            )
        if final is None:
            raise ValueError("多轮输入没有 user 消息")
        return AdapterRunResult(
            system_status=final.status.value,
            answer=final.answer,
            raw_result=final.model_dump(mode="json"),
            turns=turns,
            error=final.error,
        )


class RealAdapterFactory:
    """生产运行时的适配器工厂；共享无状态组件，隔离用户和 ChatSession。"""

    def __init__(
        self,
        *,
        rag_pipeline: NaiveRAGPipeline,
        llm_client,
        db_client,
        top_k: int,
        strategy: ChunkStrategy,
        current_date,
        no_reranker: bool = False,
        adaptive_knowledge_mode: str = "naive",
        enable_evidence_termination: bool = False,
        enable_evidence_verifier: bool = False,
        enable_planning_optimization: bool = False,
        enable_context_resolution: bool = False,
    ) -> None:
        self.rag_pipeline = rag_pipeline
        self.llm_client = llm_client
        self.db_client = db_client
        self.top_k = top_k
        self.strategy = strategy
        self.current_date = current_date
        self.no_reranker = no_reranker
        self.adaptive_knowledge_mode = adaptive_knowledge_mode
        self.enable_evidence_termination = enable_evidence_termination
        self.enable_evidence_verifier = enable_evidence_verifier
        self.enable_planning_optimization = enable_planning_optimization
        self.enable_context_resolution = enable_context_resolution

    def build(self, system_name, user: UserContext) -> SystemAdapter:
        from enterpriseagent.agent.nodes import AgentDependencies
        from enterpriseagent.evaluation.schemas import SystemName

        if system_name == SystemName.NAIVE_RAG:
            return RAGAdapter(
                self.rag_pipeline,
                mode="naive",
                strategy=self.strategy,
                top_k=self.top_k,
            )
        if system_name == SystemName.ADVANCED_RAG:
            return RAGAdapter(
                self.rag_pipeline,
                mode="advanced",
                strategy=self.strategy,
                top_k=self.top_k,
            )
        deps = AgentDependencies(
            llm_client=self.llm_client,
            rag_pipeline=self.rag_pipeline,
            db_client=self.db_client,
            user_context=user,
            top_k=self.top_k,
            current_date=self.current_date,
        )
        if system_name == SystemName.SINGLE_AGENT:
            return SingleAgentAdapter(deps)
        if system_name == SystemName.AGENTIC_RAG:
            return AgenticAdapter(deps)
        if system_name == SystemName.ADAPTIVE_AGENT:
            extra_kwargs: dict[str, bool] = {}
            if self.enable_planning_optimization:
                extra_kwargs["enable_planning_optimization"] = True
            if self.enable_context_resolution:
                extra_kwargs["enable_context_resolution"] = True
            return AdaptiveAdapter(
                deps,
                knowledge_mode=self.adaptive_knowledge_mode,
                enable_evidence_termination=self.enable_evidence_termination,
                enable_evidence_verifier=self.enable_evidence_verifier,
                **extra_kwargs,
            )
        raise ValueError(f"未知系统：{system_name}")
