"""文档加载与切分测试。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from enterpriseagent.data_generation.seed import render_document
from enterpriseagent.rag.ingestion.chunker import (
    ChunkingConfig,
    chunk_document,
    chunk_documents,
    chunk_stats,
)
from enterpriseagent.rag.ingestion.loader import LoadedDocument, load_active_documents
from enterpriseagent.rag.ingestion.paths import portable_source_path
from enterpriseagent.schemas.chunk import ChunkStrategy
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.document import (
    DocumentCategory,
    DocumentMetadata,
    DocumentStatus,
    EnterpriseDocument,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"


def make_document(
    *,
    document_id: str = "TEST-001",
    version: str = "1.0",
    status: DocumentStatus = DocumentStatus.ACTIVE,
    content: str = "# 测试制度\n\n## 一、总则\n\n测试内容。",
    allowed_roles: list[Role] | None = None,
    related_documents: list[str] | None = None,
) -> EnterpriseDocument:
    metadata = DocumentMetadata(
        document_id=document_id,
        title="测试制度",
        department=DepartmentId.HR,
        category=DocumentCategory.POLICY,
        version=version,
        effective_date=date(2026, 1, 1),
        status=status,
        allowed_roles=allowed_roles or [Role.EMPLOYEE, Role.MANAGER, Role.ADMIN],
        related_documents=related_documents or [],
    )
    return EnterpriseDocument(metadata=metadata, content=content)


def write_document(path: Path, document: EnterpriseDocument) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_document(document), encoding="utf-8")


def loaded(document: EnterpriseDocument, path: Path = Path("source.md")) -> LoadedDocument:
    return LoadedDocument(document=document, source_path=path)


def test_load_active_documents_from_formal_directory() -> None:
    result = load_active_documents(DOCUMENTS_DIR)

    assert result.ok
    assert len(result.documents) == 25
    assert result.skipped_inactive == []
    assert result.documents[0].document.metadata.document_id == "ADM-001"


def test_loader_skips_inactive(tmp_path: Path) -> None:
    write_document(tmp_path / "draft.md", make_document(status=DocumentStatus.DRAFT))

    result = load_active_documents(tmp_path)

    assert result.ok
    assert result.documents == []
    assert result.skipped_inactive == [tmp_path / "draft.md"]


def test_loader_detects_duplicate_id(tmp_path: Path) -> None:
    write_document(tmp_path / "a.md", make_document())
    write_document(tmp_path / "b.md", make_document())

    result = load_active_documents(tmp_path)

    assert not result.ok
    assert {issue.code for issue in result.issues} == {"duplicate_id"}
    assert result.documents == []


def test_loader_detects_version_conflict(tmp_path: Path) -> None:
    write_document(tmp_path / "v1.md", make_document(version="1.0"))
    write_document(tmp_path / "v2.md", make_document(version="2.0"))

    result = load_active_documents(tmp_path)

    assert not result.ok
    assert {issue.code for issue in result.issues} == {"version_conflict"}


def test_loader_detects_malformed_file(tmp_path: Path) -> None:
    (tmp_path / "bad.md").write_text("# 没有 Front Matter", encoding="utf-8")

    result = load_active_documents(tmp_path)

    assert not result.ok
    assert result.issues[0].code == "parse_error"


def test_fixed_size_boundaries_and_overlap() -> None:
    document = make_document(content="x" * 250)
    config = ChunkingConfig(chunk_size=100, chunk_overlap=20)

    chunks = chunk_document(loaded(document), ChunkStrategy.FIXED_SIZE, config)

    assert len(chunks) == 3
    assert all(len(chunk.content) <= 100 for chunk in chunks)
    assert chunks[0].char_start == 0
    assert chunks[1].char_start == chunks[0].char_end - 20
    assert all(chunk.chunk_index == index for index, chunk in enumerate(chunks))


def test_chunk_id_is_deterministic_and_config_sensitive() -> None:
    document = make_document(content="固定切分内容。" * 100)
    item = loaded(document)
    first = chunk_document(item, ChunkStrategy.FIXED_SIZE, ChunkingConfig(100, 20))
    second = chunk_document(item, ChunkStrategy.FIXED_SIZE, ChunkingConfig(100, 20))
    changed = chunk_document(item, ChunkStrategy.FIXED_SIZE, ChunkingConfig(120, 20))

    assert [chunk.chunk_id for chunk in first] == [
        chunk.chunk_id for chunk in second
    ]
    assert {chunk.chunk_id for chunk in first} != {
        chunk.chunk_id for chunk in changed
    }


def test_chunk_metadata_permissions_and_location() -> None:
    document = make_document(
        content="# 测试制度\n\n## 一、总则\n\n权限测试内容。" * 5,
        allowed_roles=[Role.MANAGER, Role.ADMIN],
        related_documents=["HR-001"],
    )
    path = Path("data/documents/hr/TEST-001_v1.0.md")

    chunks = chunk_document(
        loaded(document, path),
        ChunkStrategy.MARKDOWN_STRUCTURE,
        ChunkingConfig(200, 20),
    )

    assert chunks
    for chunk in chunks:
        assert chunk.document_id == "TEST-001"
        assert chunk.title == "测试制度"
        assert chunk.version == "1.0"
        assert chunk.effective_date == date(2026, 1, 1)
        assert chunk.status == DocumentStatus.ACTIVE
        assert chunk.allowed_roles == [Role.MANAGER, Role.ADMIN]
        assert chunk.related_documents == ["HR-001"]
        assert chunk.source_path == str(path)
        assert chunk.content.startswith("# 测试制度\n\n## ")


def test_markdown_chunks_keep_section_context() -> None:
    result = load_active_documents(DOCUMENTS_DIR)
    fin = next(
        item
        for item in result.documents
        if item.document.metadata.document_id == "FIN-001"
    )

    chunks = chunk_document(
        fin,
        ChunkStrategy.MARKDOWN_STRUCTURE,
        ChunkingConfig(),
    )

    assert len(chunks) == 6
    assert [chunk.section for chunk in chunks] == [
        "一、制度目的",
        "二、住宿标准",
        "三、金额计算规则",
        "四、出差审批",
        "五、报销材料",
        "六、附则",
    ]
    for chunk in chunks:
        assert chunk.content.startswith(
            f"# 差旅费用管理制度\n\n## {chunk.section}\n\n"
        )


def test_oversized_table_is_kept_whole() -> None:
    rows = "\n".join(f"| 城市{i} | {400 + i} |" for i in range(20))
    content = (
        "# 表格测试制度\n\n"
        "## 一、住宿标准\n\n"
        "以下为住宿标准：\n\n"
        "| 城市 | 标准 |\n| --- | --- |\n"
        f"{rows}\n"
    )
    document = make_document(content=content)
    config = ChunkingConfig(chunk_size=120, chunk_overlap=20)

    chunks = chunk_document(
        loaded(document),
        ChunkStrategy.MARKDOWN_STRUCTURE,
        config,
    )

    table_chunks = [
        chunk for chunk in chunks if "| 城市 | 标准 |" in chunk.content
    ]
    assert len(table_chunks) == 1
    table_chunk = table_chunks[0]
    assert table_chunk.is_oversized
    assert table_chunk.content.count("| 城市") == 21
    assert "| 城市19 | 419 |" in table_chunk.content


def test_portable_source_path_normalizes_project_and_legacy_absolute_paths(
    tmp_path: Path,
) -> None:
    assert (
        portable_source_path(PROJECT_ROOT / "data/documents/hr/HR-001_v1.0.md")
        == "data/documents/hr/HR-001_v1.0.md"
    )
    assert (
        portable_source_path(
            "/legacy/build-host/workspace/"
            "data/document_samples/source/FIN-001_travel_policy.pdf"
        )
        == "data/document_samples/source/FIN-001_travel_policy.pdf"
    )
    assert portable_source_path("data/documents/hr/HR-001_v1.0.md") == (
        "data/documents/hr/HR-001_v1.0.md"
    )
    assert portable_source_path(tmp_path / "external.md") == "external.md"


def test_new_markdown_chunks_store_project_relative_source_path() -> None:
    result = load_active_documents(DOCUMENTS_DIR)
    assert result.ok
    chunks = chunk_documents(
        result.documents,
        ChunkStrategy.MARKDOWN_STRUCTURE,
        ChunkingConfig(),
    )
    assert chunks
    assert all(not chunk.source_path.startswith("/") for chunk in chunks)
    assert all(chunk.source_path.startswith("data/documents/") for chunk in chunks)


def test_chunk_stats_report_duplicates_and_oversized() -> None:
    document = make_document(content="重复内容。" * 50)
    chunks = chunk_document(
        loaded(document),
        ChunkStrategy.FIXED_SIZE,
        ChunkingConfig(20, 0),
    )
    stats = chunk_stats(chunks)

    assert stats["count"] == len(chunks)
    assert stats["min_length"] <= stats["max_length"]
    assert stats["oversized_count"] == 0
    assert stats["duplicate_rate"] > 0


def test_batch_chunking_uses_document_order() -> None:
    documents = [
        loaded(make_document(document_id="TEST-002"), Path("b.md")),
        loaded(make_document(document_id="TEST-001"), Path("a.md")),
    ]

    chunks = chunk_documents(
        documents,
        ChunkStrategy.MARKDOWN_STRUCTURE,
        ChunkingConfig(),
    )

    assert {chunk.document_id for chunk in chunks} == {"TEST-001", "TEST-002"}
    assert chunks[0].document_id == "TEST-001"


def test_invalid_config_rejected() -> None:
    with pytest.raises(ValueError):
        ChunkingConfig(chunk_size=100, chunk_overlap=100)
