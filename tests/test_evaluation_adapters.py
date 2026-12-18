"""四种系统适配器与多轮输入隔离测试。"""

from __future__ import annotations

from types import SimpleNamespace

from enterpriseagent.evaluation.adapters import (
    AgenticAdapter,
    RAGAdapter,
    SingleAgentAdapter,
)
from enterpriseagent.evaluation.schemas import RunInput
from enterpriseagent.rag.schemas import RAGResult
from enterpriseagent.schemas.agent import AgentIntent, AgentResult, AgentStatus
from enterpriseagent.schemas.chunk import ChunkStrategy
from enterpriseagent.schemas.company import Role
from enterpriseagent.tools.business import DepartmentId, UserContext

USER = UserContext(
    employee_id="E0002",
    role=Role.EMPLOYEE,
    department=DepartmentId.HR,
)


class FakeRAG:
    def __init__(self) -> None:
        self.calls = []

    def answer(self, question, role, **kwargs):
        self.calls.append((question, role, kwargs))
        return RAGResult(
            status="success",
            question=question,
            role=Role(role),
            strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
            answer="RAG 答案",
            retrieved=[],
            scores={},
            citations=[],
            token_usage={"query_embedding": 3, "llm_total": 5},
            latencies_ms={"total_ms": 10.0},
        )


def make_agent_result(question: str, answer: str) -> AgentResult:
    return AgentResult(
        status=AgentStatus.SUCCESS,
        question=question,
        intent=AgentIntent.AGENTIC,
        answer=answer,
        token_usage={"agent_decide_total": 3, "agent_answer_total": 2},
        token_usage_available={
            "agent_decide_total": True,
            "agent_answer_total": True,
        },
        latencies_ms={"total_ms": 4.0},
        execution_trace=[{"node": "decide", "status": "tool_calls"}],
        iterations=2,
        requested_tool_call_count=1,
        executed_tool_call_count=1,
        retrieval_count=0,
        requested_retrieval_count=0,
    )


def test_rag_adapter_uses_trusted_role_and_mode() -> None:
    rag = FakeRAG()
    adapter = RAGAdapter(
        rag,  # type: ignore[arg-type]
        mode="advanced",
        strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
        top_k=5,
    )
    result = adapter.run(
        RunInput(employee_id="E0002", question="制度问题"),
        USER,
    )
    assert result.system_status == "success"
    assert result.answer == "RAG 答案"
    assert rag.calls[0][1] == Role.EMPLOYEE
    assert rag.calls[0][2]["mode"] == "advanced"


def test_single_agent_adapter_returns_real_result() -> None:
    calls = []

    def runner(question, deps):
        calls.append(question)
        return make_agent_result(question, "单轮答案")

    adapter = SingleAgentAdapter(
        SimpleNamespace(),  # type: ignore[arg-type]
        runner=runner,  # type: ignore[arg-type]
    )
    result = adapter.run(RunInput(employee_id="E0002", question="问题"), USER)
    assert calls == ["问题"]
    assert result.system_status == "success"
    assert result.answer == "单轮答案"
    assert result.raw_result is not None


def test_agentic_multi_turn_only_sends_user_messages_and_isolates_sessions() -> None:
    sessions = []

    class FakeSession:
        def __init__(self) -> None:
            self.messages = []

        def ask(self, message):
            self.messages.append(message)
            return make_agent_result(message, f"回答:{message}")

    def factory(deps):
        session = FakeSession()
        sessions.append(session)
        return session

    adapter = AgenticAdapter(
        SimpleNamespace(),  # type: ignore[arg-type]
        session_factory=factory,  # type: ignore[arg-type]
    )
    input_data = RunInput(
        employee_id="E0002",
        question="第二轮",
        user_messages=["第一轮", "第二轮"],
    )
    first = adapter.run(input_data, USER)
    adapter.run(input_data, USER)

    assert len(sessions) == 2
    assert sessions[0] is not sessions[1]
    assert sessions[0].messages == ["第一轮", "第二轮"]
    assert first.turns[0].user_message == "第一轮"
    assert first.turns[-1].answer == "回答:第二轮"
    assert first.answer == "回答:第二轮"


def test_agentic_single_turn_uses_runner() -> None:
    calls = []

    def runner(question, deps):
        calls.append(question)
        return make_agent_result(question, "Agentic 单轮")

    adapter = AgenticAdapter(
        SimpleNamespace(),  # type: ignore[arg-type]
        runner=runner,  # type: ignore[arg-type]
    )
    result = adapter.run(RunInput(employee_id="E0002", question="单轮"), USER)
    assert calls == ["单轮"]
    assert result.turns == []
    assert result.answer == "Agentic 单轮"
