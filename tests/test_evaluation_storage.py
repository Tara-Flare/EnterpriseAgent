"""运行目录、JSONL、清单和断点续跑测试。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from enterpriseagent.evaluation.schemas import (
    CapabilitySupport,
    EvaluationRunRecord,
    ExecutionStatus,
    RunSummary,
    Scope,
    SystemName,
)
from enterpriseagent.evaluation.storage import (
    RunStorage,
    build_manifest,
    config_fingerprint,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_record() -> EvaluationRunRecord:
    return EvaluationRunRecord(
        run_id="run-test",
        system_name=SystemName.NAIVE_RAG,
        sample_id="EV-0001",
        split="dev",
        scope=Scope.COMMON,
        question_type="single_document",
        group_id="G01",
        user_id="E0001",
        capability_support=CapabilitySupport.SUPPORTED,
        execution_status=ExecutionStatus.COMPLETED,
        system_status="success",
        question="问题",
        answer="答案",
        raw_result={"status": "success", "answer": "答案"},
    )


def make_manifest() -> dict:
    settings = SimpleNamespace(
        llm_model="test-chat",
        embedding_model="test-embedding",
        rerank_model="test-rerank",
        qdrant_url="http://127.0.0.1:6333",
    )
    return build_manifest(
        run_id="run-test",
        config={"split": "dev", "systems": ["naive_rag"]},
        plan=[{"system_name": "naive_rag", "sample_id": "EV-0001"}],
        project_root=PROJECT_ROOT,
        settings=settings,
        strategy="markdown",
        top_k=5,
        no_reranker=False,
        gold_manifest_sha256="a" * 64,
        gold_dataset_sha256="b" * 64,
        gold_manifest={"evaluation_version": "test-gold"},
    )


def test_storage_append_resume_and_summary(tmp_path: Path) -> None:
    storage = RunStorage(tmp_path / "run")
    storage.initialize(make_manifest())
    record = make_record()
    storage.append_result(record)
    assert storage.completed_keys() == {"naive_rag:EV-0001"}
    assert len(storage.load_result_payloads()) == 1

    storage.write_summary(
        RunSummary(
            run_id="run-test",
            total_tasks=1,
            completed=1,
            not_applicable=0,
            infrastructure_errors=0,
            system_errors=0,
        )
    )
    storage.finish_manifest(status="completed")
    assert storage.summary_path.exists()
    assert storage.manifest_path.exists()
    assert "completed" in storage.manifest_path.read_text(encoding="utf-8")


def test_resume_requires_same_config(tmp_path: Path) -> None:
    storage = RunStorage(tmp_path / "run")
    storage.initialize(make_manifest())
    changed = make_manifest()
    changed["config_hash"] = config_fingerprint({"different": True})
    with pytest.raises(ValueError, match="配置"):
        storage.initialize(changed, resume=True)


def test_manifest_has_no_secret_fields() -> None:
    manifest = make_manifest()
    text = str(manifest).lower()
    assert "api_key" not in text
    assert "password" not in text
    assert "secret" not in text
    assert manifest["config_hash"]
    assert manifest["models"]["llm"] == "test-chat"
    assert manifest["retrieval"]["markdown_collection"] == "enterprise_chunks_markdown_v1"
    assert manifest["retrieval"]["chunk_file_sha256"]["markdown"]


def test_error_record_is_persisted(tmp_path: Path) -> None:
    storage = RunStorage(tmp_path / "run")
    storage.initialize(make_manifest())
    record = make_record().model_copy(
        update={
            "execution_status": ExecutionStatus.SYSTEM_ERROR,
            "error": "boom",
        }
    )
    storage.append_result(record)
    storage.append_error(record)
    assert storage.errors_path.exists()
    assert "boom" in storage.errors_path.read_text(encoding="utf-8")


def test_resume_fingerprint_covers_models_and_retrieval() -> None:
    original = make_manifest()
    settings = SimpleNamespace(
        llm_model="different-chat",
        embedding_model="test-embedding",
        rerank_model="test-rerank",
        qdrant_url="http://127.0.0.1:6333",
    )
    changed = build_manifest(
        run_id="run-test",
        config={"split": "dev", "systems": ["naive_rag"]},
        plan=[{"system_name": "naive_rag", "sample_id": "EV-0001"}],
        project_root=PROJECT_ROOT,
        settings=settings,
        strategy="markdown",
        top_k=5,
        no_reranker=False,
        gold_manifest_sha256="a" * 64,
        gold_dataset_sha256="b" * 64,
        gold_manifest={"evaluation_version": "test-gold"},
    )
    assert changed["config_hash"] != original["config_hash"]
