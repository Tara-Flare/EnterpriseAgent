"""候选文档批准流程测试。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from enterpriseagent.data_generation.approval import (
    APPROVED_DISCLAIMER,
    approve_documents,
)
from enterpriseagent.data_generation.document_generator import CANDIDATE_DISCLAIMER
from enterpriseagent.data_generation.quality import load_document_file
from enterpriseagent.schemas.document import DocumentStatus

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"
CATALOG_PATH = PROJECT_ROOT / "configs" / "document_catalog.yaml"
CANDIDATES_ROOT = PROJECT_ROOT / "data" / "candidates"


def copy_candidate(
    tmp_path: Path,
    document_id: str,
    department: str,
    version: str,
) -> tuple[Path, Path, Path]:
    candidates_dir = tmp_path / "candidates"
    documents_dir = tmp_path / "documents"
    log_path = tmp_path / "review" / "approval_log.jsonl"
    filename = f"{document_id}_v{version}.md"
    source = candidates_dir / department / filename
    source.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        CANDIDATES_ROOT / department / filename,
        source,
    )
    return candidates_dir, documents_dir, log_path


def approve(
    document_ids: list[str],
    candidates_dir: Path,
    documents_dir: Path,
    log_path: Path,
    *,
    reviewer: str = "tester",
    note: str | None = "review passed",
):
    return approve_documents(
        document_ids,
        config_path=CONFIG_PATH,
        catalog_path=CATALOG_PATH,
        candidates_dir=candidates_dir,
        documents_dir=documents_dir,
        log_path=log_path,
        reviewer=reviewer,
        note=note,
    )


def test_approve_candidate_writes_active_document_and_log(tmp_path: Path) -> None:
    candidates_dir, documents_dir, log_path = copy_candidate(
        tmp_path, "HR-002", "hr", "1.0"
    )
    source = candidates_dir / "hr" / "HR-002_v1.0.md"
    source_bytes = source.read_bytes()

    result = approve(["HR-002"], candidates_dir, documents_dir, log_path)

    assert result.ok
    assert result.counts == {"approved": 1, "failed": 0}
    target = documents_dir / "hr" / "HR-002_v1.0.md"
    approved = load_document_file(target)
    assert approved.metadata.status == DocumentStatus.ACTIVE
    assert APPROVED_DISCLAIMER in approved.content
    assert CANDIDATE_DISCLAIMER not in approved.content

    candidate = load_document_file(source)
    assert candidate.metadata.status == DocumentStatus.DRAFT
    assert source.read_bytes() == source_bytes

    record = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert record["document_id"] == "HR-002"
    assert record["reviewer"] == "tester"
    assert record["note"] == "review passed"
    assert record["source_sha256"]
    assert record["approved_sha256"]


def test_existing_formal_document_is_not_overwritten(tmp_path: Path) -> None:
    candidates_dir, documents_dir, log_path = copy_candidate(
        tmp_path, "HR-002", "hr", "1.0"
    )
    target = documents_dir / "hr" / "HR-002_v1.0.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("existing formal document", encoding="utf-8")

    result = approve(["HR-002"], candidates_dir, documents_dir, log_path)

    assert result.counts == {"approved": 0, "failed": 1}
    assert "禁止覆盖" in (result.items[0].error or "")
    assert target.read_text(encoding="utf-8") == "existing formal document"


def test_unknown_document_id_fails(tmp_path: Path) -> None:
    candidates_dir = tmp_path / "candidates"
    documents_dir = tmp_path / "documents"
    log_path = tmp_path / "review" / "approval_log.jsonl"

    result = approve(["HR-099"], candidates_dir, documents_dir, log_path)

    assert result.counts == {"approved": 0, "failed": 1}
    assert result.items[0].error is not None
    assert "document_catalog" in result.items[0].error


def test_missing_candidate_fails(tmp_path: Path) -> None:
    candidates_dir = tmp_path / "candidates"
    documents_dir = tmp_path / "documents"
    log_path = tmp_path / "review" / "approval_log.jsonl"

    result = approve(["HR-002"], candidates_dir, documents_dir, log_path)

    assert result.counts == {"approved": 0, "failed": 1}
    assert result.items[0].error == "候选文档不存在"


def test_invalid_candidate_fails_quality_check(tmp_path: Path) -> None:
    candidates_dir, documents_dir, log_path = copy_candidate(
        tmp_path, "HR-002", "hr", "1.0"
    )
    source = candidates_dir / "hr" / "HR-002_v1.0.md"
    source.write_text(
        source.read_text(encoding="utf-8") + "\n待补充\n",
        encoding="utf-8",
    )

    result = approve(["HR-002"], candidates_dir, documents_dir, log_path)

    assert result.counts == {"approved": 0, "failed": 1}
    assert "质量校验未通过" in (result.items[0].error or "")
    assert not (documents_dir / "hr" / "HR-002_v1.0.md").exists()
    assert not log_path.exists()


def test_template_artifact_blocks_approval(tmp_path: Path) -> None:
    candidates_dir, documents_dir, log_path = copy_candidate(
        tmp_path, "HR-002", "hr", "1.0"
    )
    source = candidates_dir / "hr" / "HR-002_v1.0.md"
    source.write_text(
        source.read_text(encoding="utf-8") + "\nrequirement_review_days = 2\n",
        encoding="utf-8",
    )

    result = approve(["HR-002"], candidates_dir, documents_dir, log_path)

    assert result.counts == {"approved": 0, "failed": 1}
    assert "content.template_artifact" in (result.items[0].error or "")
    assert not (documents_dir / "hr" / "HR-002_v1.0.md").exists()


def test_mixed_batch_approves_valid_and_reports_invalid(tmp_path: Path) -> None:
    candidates_dir, documents_dir, log_path = copy_candidate(
        tmp_path, "HR-002", "hr", "1.0"
    )

    result = approve(
        ["HR-002", "HR-099"],
        candidates_dir,
        documents_dir,
        log_path,
    )

    assert result.counts == {"approved": 1, "failed": 1}
    assert (documents_dir / "hr" / "HR-002_v1.0.md").is_file()
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 1


def test_log_failure_rolls_back_formal_document(tmp_path: Path) -> None:
    candidates_dir, documents_dir, log_path = copy_candidate(
        tmp_path, "HR-002", "hr", "1.0"
    )
    log_path.mkdir(parents=True)

    result = approve(["HR-002"], candidates_dir, documents_dir, log_path)

    target = documents_dir / "hr" / "HR-002_v1.0.md"
    assert result.counts == {"approved": 0, "failed": 1}
    assert not target.exists()
    assert (candidates_dir / "hr" / "HR-002_v1.0.md").is_file()


def test_empty_document_ids_rejected(tmp_path: Path) -> None:
    candidates_dir = tmp_path / "candidates"
    documents_dir = tmp_path / "documents"
    log_path = tmp_path / "review" / "approval_log.jsonl"

    with pytest.raises(ValueError, match="至少指定"):
        approve([], candidates_dir, documents_dir, log_path)
