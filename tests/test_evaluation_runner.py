"""统一评估调度、身份校验、隔离和断点续跑测试。"""

from __future__ import annotations

from pathlib import Path

from enterpriseagent.evaluation.dataset import (
    load_gold_selection,
    plan_tasks,
)
from enterpriseagent.evaluation.runner import EvaluationRunner
from enterpriseagent.evaluation.schemas import (
    AdapterRunResult,
    AdapterTurnResult,
    Scope,
    SystemName,
)
from enterpriseagent.evaluation.storage import RunStorage
from enterpriseagent.schemas.evaluation import DatasetSplit
from enterpriseagent.tools.business import DepartmentId, Role, UserContext

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeFactory:
    def __init__(self, result: AdapterRunResult | Exception) -> None:
        self.result = result
        self.calls = 0

    def build(self, system_name, user):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result

        class FakeAdapter:
            def run(inner, input_data, trusted_user):
                return self.result

        return FakeAdapter()


def make_storage(tmp_path: Path, resume: bool = False) -> RunStorage:
    storage = RunStorage(tmp_path / "run")
    storage.initialize(
        {
            "run_id": "run-test",
            "config_hash": "same-config",
        },
        resume=resume,
    )
    return storage


def identity_for(selection, sample_id):
    sample = next(item for item in selection.samples if item.sample_id == sample_id)
    return UserContext(
        employee_id=sample.user_identity.user_id,
        role=sample.user_identity.role,
        department=sample.user_identity.department,
    )


def test_runner_persists_result_and_preserves_agent_counts(tmp_path: Path) -> None:
    selection = load_gold_selection(PROJECT_ROOT, split=DatasetSplit.DEV)
    task = plan_tasks(
        selection,
        scope=Scope.COMMON,
        systems=[SystemName.SINGLE_AGENT],
        sample_ids=["EV-0021"],
    )[0]
    raw = {
        "status": "success",
        "answer": "答案",
        "citations": [],
        "knowledge_chunks": [],
        "business_sources": [],
        "execution_trace": [{"node": "business", "status": "success"}],
        "token_usage": {"agent_decide_total": 4},
        "token_usage_available": {"agent_decide_total": True},
        "latencies_ms": {"total_ms": 12.0},
        "iterations": 2,
        "requested_tool_call_count": 1,
        "executed_tool_call_count": 1,
        "skipped_tool_call_count": 0,
        "duplicate_tool_call_count": 0,
        "retrieval_count": 0,
        "requested_retrieval_count": 0,
    }
    factory = FakeFactory(
        AdapterRunResult(system_status="success", answer="答案", raw_result=raw)
    )
    storage = make_storage(tmp_path)
    summary = EvaluationRunner(
        run_id="run-test",
        storage=storage,
        identity_loader=lambda employee_id: identity_for(selection, "EV-0021"),
        adapter_factory=factory,
        take_init_ms=lambda: 12.5,
    ).run([task])
    payload = storage.load_result_payloads()[0]
    assert summary.completed == 1
    assert payload["execution_status"] == "completed"
    assert payload["capability_support"] == "supported"
    assert payload["iterations"] == 2
    assert payload["executed_tool_call_count"] == 1
    assert payload["raw_result"]["answer"] == "答案"
    assert payload["cold_start"] is True
    assert payload["latencies_ms"]["knowledge_component_init_ms"] == 12.5
    assert payload["latencies_ms"]["identity_load_ms"] >= 0
    assert storage.summary_path.exists()
    assert storage.manifest_path.exists()


def test_unsupported_task_is_not_applicable_and_not_called(tmp_path: Path) -> None:
    selection = load_gold_selection(PROJECT_ROOT, split=DatasetSplit.DEV)
    tasks = plan_tasks(
        selection,
        scope=Scope.END_TO_END,
        systems=[SystemName.NAIVE_RAG],
    )
    task = next(
        item for item in tasks if item.sample.question_type.value == "multi_turn"
    )
    factory = FakeFactory(AdapterRunResult(system_status="success", answer="不应调用"))
    storage = make_storage(tmp_path)
    summary = EvaluationRunner(
        run_id="run-test",
        storage=storage,
        identity_loader=lambda employee_id: identity_for(selection, task.sample.sample_id),
        adapter_factory=factory,
    ).run([task])
    payload = storage.load_result_payloads()[0]
    assert summary.not_applicable == 1
    assert factory.calls == 0
    assert payload["execution_status"] == "not_applicable"
    assert payload["system_status"] is None
    assert payload["answer"] == ""


def test_identity_mismatch_is_infrastructure_error(tmp_path: Path) -> None:
    selection = load_gold_selection(PROJECT_ROOT, split=DatasetSplit.DEV)
    task = plan_tasks(
        selection,
        scope=Scope.COMMON,
        systems=[SystemName.NAIVE_RAG],
        sample_ids=["EV-0021"],
    )[0]
    factory = FakeFactory(AdapterRunResult(system_status="success", answer="不应调用"))
    storage = make_storage(tmp_path)
    summary = EvaluationRunner(
        run_id="run-test",
        storage=storage,
        identity_loader=lambda employee_id: UserContext(
            employee_id="E9999",
            role=Role.ADMIN,
            department=DepartmentId.IT,
        ),
        adapter_factory=factory,
    ).run([task])
    payload = storage.load_result_payloads()[0]
    assert summary.infrastructure_errors == 1
    assert factory.calls == 0
    assert payload["execution_status"] == "infrastructure_error"
    assert payload["error"]
    assert storage.errors_path.exists()


def test_single_sample_exception_does_not_lose_completed_results(tmp_path: Path) -> None:
    selection = load_gold_selection(PROJECT_ROOT, split=DatasetSplit.DEV)
    tasks = plan_tasks(
        selection,
        scope=Scope.COMMON,
        systems=[SystemName.AGENTIC_RAG],
        sample_ids=["EV-0021", "EV-0022"],
    )
    factory = FakeFactory(RuntimeError("adapter failed"))
    storage = make_storage(tmp_path)
    summary = EvaluationRunner(
        run_id="run-test",
        storage=storage,
        identity_loader=lambda employee_id: identity_for(
            selection,
            next(task.sample.sample_id for task in tasks if task.sample.user_identity.user_id == employee_id),
        ),
        adapter_factory=factory,
    ).run(tasks)
    payloads = storage.load_result_payloads()
    assert len(payloads) == 2
    assert summary.system_errors == 2
    assert storage.errors_path.exists()
    assert all(item["execution_status"] == "system_error" for item in payloads)


def test_multi_turn_tokens_are_summed_not_session_reused(tmp_path: Path) -> None:
    selection = load_gold_selection(PROJECT_ROOT, split=DatasetSplit.DEV)
    task = plan_tasks(
        selection,
        scope=Scope.END_TO_END,
        systems=[SystemName.AGENTIC_RAG],
        sample_ids=["EV-0020"],
    )[0]
    first_raw = {
        "status": "success",
        "answer": "第一轮",
        "token_usage": {"agent_decide_total": 3, "agent_answer_total": 2},
        "token_usage_available": {"agent_decide_total": True, "agent_answer_total": True},
        "latencies_ms": {"total_ms": 5.0},
        "iterations": 2,
        "requested_tool_call_count": 1,
        "executed_tool_call_count": 1,
        "skipped_tool_call_count": 0,
        "duplicate_tool_call_count": 0,
        "retrieval_count": 0,
        "requested_retrieval_count": 0,
    }
    second_raw = {
        "status": "not_found",
        "answer": "第二轮",
        "token_usage": {"agent_decide_total": 7, "agent_answer_total": 4},
        "token_usage_available": {"agent_decide_total": True, "agent_answer_total": True},
        "latencies_ms": {"total_ms": 6.0},
        "iterations": 1,
        "requested_tool_call_count": 1,
        "executed_tool_call_count": 1,
        "skipped_tool_call_count": 0,
        "duplicate_tool_call_count": 0,
        "retrieval_count": 0,
        "requested_retrieval_count": 0,
    }
    result = AdapterRunResult(
        system_status="not_found",
        answer="第二轮",
        raw_result=second_raw,
        turns=[
            AdapterTurnResult(
                user_message="第一轮",
                system_status="success",
                answer="第一轮",
                raw_result=first_raw,
            ),
            AdapterTurnResult(
                user_message="第二轮",
                system_status="not_found",
                answer="第二轮",
                raw_result=second_raw,
            ),
        ],
    )
    storage = make_storage(tmp_path)
    EvaluationRunner(
        run_id="run-test",
        storage=storage,
        identity_loader=lambda employee_id: identity_for(selection, "EV-0020"),
        adapter_factory=FakeFactory(result),
    ).run([task])
    payload = storage.load_result_payloads()[0]
    assert payload["token_usage"]["agent_decide_total"] == 10
    assert payload["token_usage"]["agent_answer_total"] == 6
    assert len(payload["turns"]) == 2
    assert payload["turns"][1]["user_message"] == "第二轮"
    assert payload["requested_tool_call_count"] == 2
    assert payload["executed_tool_call_count"] == 2
    assert payload["skipped_tool_call_count"] == 0
    assert payload["duplicate_tool_call_count"] == 0
    assert payload["retrieval_count"] == 0
    assert payload["turns"][0]["executed_tool_call_count"] == 1
    assert payload["turns"][1]["executed_tool_call_count"] == 1


def test_resume_skips_completed_task(tmp_path: Path) -> None:
    selection = load_gold_selection(PROJECT_ROOT, split=DatasetSplit.DEV)
    tasks = plan_tasks(
        selection,
        scope=Scope.COMMON,
        systems=[SystemName.NAIVE_RAG],
        sample_ids=["EV-0021", "EV-0022"],
    )
    storage = make_storage(tmp_path)
    factory = FakeFactory(
        AdapterRunResult(
            system_status="success",
            answer="ok",
            raw_result={"status": "success", "answer": "ok"},
        )
    )
    runner = EvaluationRunner(
        run_id="run-test",
        storage=storage,
        identity_loader=lambda employee_id: identity_for(
            selection,
            next(task.sample.sample_id for task in tasks if task.sample.user_identity.user_id == employee_id),
        ),
        adapter_factory=factory,
    )
    runner.run(tasks)
    assert len(storage.load_result_payloads()) == 2
    runner.run(tasks, resume=True)
    assert len(storage.load_result_payloads()) == 2


def test_missing_token_usage_is_not_fabricated_as_zero(tmp_path: Path) -> None:
    selection = load_gold_selection(PROJECT_ROOT, split=DatasetSplit.DEV)
    task = plan_tasks(
        selection,
        scope=Scope.COMMON,
        systems=[SystemName.SINGLE_AGENT],
        sample_ids=["EV-0021"],
    )[0]
    raw = {
        "status": "success",
        "answer": "答案",
        "token_usage": {},
        "token_usage_available": {"agent_answer_total": False},
        "latencies_ms": {"total_ms": 1.0},
    }
    storage = make_storage(tmp_path)
    EvaluationRunner(
        run_id="run-test",
        storage=storage,
        identity_loader=lambda employee_id: identity_for(selection, "EV-0021"),
        adapter_factory=FakeFactory(
            AdapterRunResult(system_status="success", answer="答案", raw_result=raw)
        ),
    ).run([task])
    payload = storage.load_result_payloads()[0]
    assert payload["token_usage"] == {}
    assert payload["token_usage_available"]["agent_answer_total"] is False


def test_permission_denied_is_completed_not_system_error(tmp_path: Path) -> None:
    selection = load_gold_selection(PROJECT_ROOT, split=DatasetSplit.DEV)
    task = plan_tasks(
        selection,
        scope=Scope.END_TO_END,
        systems=[SystemName.SINGLE_AGENT],
        sample_ids=["EV-0099"],
    )[0]
    raw = {
        "status": "permission_denied",
        "answer": "当前身份无权访问该业务数据。",
        "error": "当前管理者无权访问其他部门员工数据",
        "token_usage": {},
        "token_usage_available": {},
        "latencies_ms": {"total_ms": 2.0},
    }
    storage = make_storage(tmp_path)
    summary = EvaluationRunner(
        run_id="run-test",
        storage=storage,
        identity_loader=lambda employee_id: identity_for(selection, "EV-0099"),
        adapter_factory=FakeFactory(
            AdapterRunResult(
                system_status="permission_denied",
                answer="当前身份无权访问该业务数据。",
                raw_result=raw,
                error="当前管理者无权访问其他部门员工数据",
            )
        ),
    ).run([task])
    payload = storage.load_result_payloads()[0]
    assert summary.completed == 1
    assert summary.system_errors == 0
    assert payload["execution_status"] == "completed"
    assert payload["system_status"] == "permission_denied"


def test_single_agent_missing_counts_are_derived_from_trace(tmp_path: Path) -> None:
    selection = load_gold_selection(PROJECT_ROOT, split=DatasetSplit.DEV)
    task = plan_tasks(
        selection,
        scope=Scope.COMMON,
        systems=[SystemName.SINGLE_AGENT],
        sample_ids=["EV-0021"],
    )[0]
    raw = {
        "status": "success",
        "intent": "knowledge",
        "answer": "知识答案",
        "execution_trace": [{"node": "knowledge", "status": "success"}],
        "token_usage": {"route_native_total": 4, "llm_total": 8},
        "token_usage_available": {"route_native_total": True, "llm_total": True},
        "iterations": 0,
        "requested_tool_call_count": 0,
        "executed_tool_call_count": 0,
        "retrieval_count": 0,
    }
    storage = make_storage(tmp_path)
    EvaluationRunner(
        run_id="run-test",
        storage=storage,
        identity_loader=lambda employee_id: identity_for(selection, "EV-0021"),
        adapter_factory=FakeFactory(
            AdapterRunResult(system_status="success", answer="知识答案", raw_result=raw)
        ),
    ).run([task])
    payload = storage.load_result_payloads()[0]
    assert payload["executed_tool_call_count"] == 1
    assert payload["requested_tool_call_count"] == 1
    assert payload["retrieval_count"] == 1
    assert payload["token_usage"] == {"route_native_total": 4, "llm_total": 8}
