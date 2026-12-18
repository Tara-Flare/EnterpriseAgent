"""Gold 加载、任务选择和运行输入测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from enterpriseagent.evaluation.dataset import (
    build_run_input,
    load_gold_selection,
    plan_tasks,
)
from enterpriseagent.evaluation.schemas import BASELINE_SYSTEMS, Scope, SystemName
from enterpriseagent.schemas.evaluation import DatasetSplit, QuestionType

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_dev_load_and_common_counts() -> None:
    selection = load_gold_selection(PROJECT_ROOT, split=DatasetSplit.DEV)
    assert len(selection.samples) == 30
    common = plan_tasks(
        selection,
        scope=Scope.COMMON,
        systems=[SystemName.AGENTIC_RAG],
    )
    assert len(common) == 15
    assert {task.sample.question_type for task in common} <= {
        QuestionType.SINGLE_DOCUMENT,
        QuestionType.CROSS_DOCUMENT,
        QuestionType.UNANSWERABLE,
        QuestionType.PERMISSION,
    }
    test_selection = load_gold_selection(
        PROJECT_ROOT, split=DatasetSplit.TEST, allow_test=True
    )
    test_common = plan_tasks(
        test_selection,
        scope=Scope.COMMON,
        systems=[SystemName.AGENTIC_RAG],
    )
    assert len(test_common) == 37


def test_test_split_requires_explicit_allow() -> None:
    with pytest.raises(ValueError, match="allow-test"):
        load_gold_selection(PROJECT_ROOT, split=DatasetSplit.TEST)


def test_run_input_contains_only_user_visible_fields() -> None:
    selection = load_gold_selection(PROJECT_ROOT, split=DatasetSplit.DEV)
    multi_turn = next(
        sample
        for sample in selection.samples
        if sample.question_type == QuestionType.MULTI_TURN
    )
    run_input = build_run_input(multi_turn)
    assert set(run_input.model_dump()) == {"employee_id", "question", "user_messages"}
    assert run_input.employee_id == multi_turn.user_identity.user_id
    assert run_input.question == multi_turn.question
    assert all(
        user_message
        in [turn.content for turn in multi_turn.conversation if turn.role.value == "user"]
        for user_message in run_input.user_messages
    )
    assert not any(
        "reference_answer" in item or "answer_keypoints" in item
        for item in run_input.model_dump()
    )


def test_plan_order_sample_filter_limit_and_seed() -> None:
    selection = load_gold_selection(PROJECT_ROOT, split=DatasetSplit.DEV)
    tasks = plan_tasks(
        selection,
        scope=Scope.COMMON,
        systems=[SystemName.NAIVE_RAG, SystemName.AGENTIC_RAG],
        sample_ids=["EV-0021", "EV-0022"],
        seed=7,
    )
    assert [task.key for task in tasks] == [
        "naive_rag:EV-0021",
        "naive_rag:EV-0022",
        "agentic_rag:EV-0021",
        "agentic_rag:EV-0022",
    ]
    assert len(
        plan_tasks(
            selection,
            scope=Scope.COMMON,
            systems=[SystemName.AGENTIC_RAG],
            limit=3,
        )
    ) == 3


def test_capability_matrix_and_end_to_end_selection() -> None:
    selection = load_gold_selection(PROJECT_ROOT, split=DatasetSplit.DEV)
    tasks = plan_tasks(
        selection,
        scope=Scope.END_TO_END,
        systems=list(BASELINE_SYSTEMS),
    )
    assert len(tasks) == 120
    multi_turn = next(
        task
        for task in tasks
        if task.system_name == SystemName.NAIVE_RAG
        and task.sample.question_type == QuestionType.MULTI_TURN
    )
    assert multi_turn.capability_support.value == "unsupported"
    agentic_multi_turn = next(
        task
        for task in tasks
        if task.system_name == SystemName.AGENTIC_RAG
        and task.sample.question_type == QuestionType.MULTI_TURN
    )
    assert agentic_multi_turn.capability_support.value == "supported"


def test_manifest_hash_change_is_rejected(tmp_path: Path) -> None:
    manifest = json.loads(
        (PROJECT_ROOT / "data" / "evaluation" / "gold_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    manifest["gold_files"]["gold_dataset"]["sha256"] = "0" * 64
    broken = tmp_path / "gold_manifest.json"
    broken.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="哈希不匹配"):
        load_gold_selection(
            PROJECT_ROOT,
            split=DatasetSplit.DEV,
            manifest_path=broken,
        )


def test_adaptive_agent_is_explicit_fifth_supported_system() -> None:
    selection = load_gold_selection(PROJECT_ROOT, split=DatasetSplit.DEV)
    tasks = plan_tasks(
        selection,
        scope=Scope.END_TO_END,
        systems=[SystemName.ADAPTIVE_AGENT],
    )
    assert len(tasks) == 30
    assert all(task.capability_support.value == "supported" for task in tasks)
    assert all(task.system_name == SystemName.ADAPTIVE_AGENT for task in tasks)
