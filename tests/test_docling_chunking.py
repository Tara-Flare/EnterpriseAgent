"""P5.2 Docling HybridChunker、表格保护与 Metadata/Provenance 回归测试。"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from enterpriseagent.data_generation.seed import render_document
from enterpriseagent.rag.ingestion import docling_chunker
from enterpriseagent.rag.ingestion.docling_chunker import (
    DEFAULT_TOKENIZER_MODEL,
    DoclingChunkingConfig,
    DoclingChunkingError,
    DoclingChunkingResult,
    DocumentMetadataError,
    ResolvedBusinessMetadata,
    TokenizerInfo,
    _chunk_id,
    chunk_docling_document,
    chunk_parsed_document,
    load_metadata_manifest,
    load_parsed_source_metadata,
    resolve_business_metadata,
    write_chunks_jsonl,
)
from enterpriseagent.rag.ingestion.docling_parser import (
    DoclingDependencyError,
    SourceMetadata,
)
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy, SourceProvenance
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.document import (
    DocumentCategory,
    DocumentMetadata,
    DocumentStatus,
    EnterpriseDocument,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARSED_DIR = (
    PROJECT_ROOT / "data" / "document_samples" / "generated" / "parsed"
)
MANIFEST_PATH = PROJECT_ROOT / "data" / "document_samples" / "metadata_manifest.json"
OLD_CHUNK_KEYS = [
    "chunk_id",
    "document_id",
    "title",
    "content",
    "section",
    "section_index",
    "version",
    "effective_date",
    "status",
    "allowed_roles",
    "related_documents",
    "source_path",
    "char_start",
    "char_end",
    "line_start",
    "line_end",
    "chunk_index",
    "strategy",
    "chunk_size",
    "chunk_overlap",
    "is_oversized",
]


def make_trusted_document(
    root: Path,
    relative_path: str,
    *,
    document_id: str = "TEST-001",
    version: str = "1.0",
    title: str = "测试制度",
    roles: list[Role] | None = None,
    status: DocumentStatus = DocumentStatus.ACTIVE,
) -> Path:
    metadata = DocumentMetadata(
        document_id=document_id,
        title=title,
        department=DepartmentId.HR,
        category=DocumentCategory.POLICY,
        version=version,
        effective_date=date(2026, 1, 1),
        status=status,
        allowed_roles=roles or [Role.EMPLOYEE, Role.MANAGER, Role.ADMIN],
        related_documents=[],
    )
    document = EnterpriseDocument(
        metadata=metadata,
        content="# 测试制度\n\n## 一、总则\n\n测试正文内容。",
    )
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_document(document), encoding="utf-8")
    return path


def write_manifest(
    root: Path,
    *,
    source_path: str = "samples/sample.pdf",
    format_name: str = "pdf",
    document_id: str = "TEST-001",
    version: str = "1.0",
    metadata_path: str = "docs/TEST-001_v1.0.md",
    sample_identity: str | None = "simulated-enterprise-sample",
) -> Path:
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "p5.2-metadata-manifest-v1",
                "documents": [
                    {
                        "source_path": source_path,
                        "format": format_name,
                        "document_id": document_id,
                        "version": version,
                        "metadata_source": {
                            "type": "markdown_front_matter",
                            "path": metadata_path,
                        },
                        "sample_identity": sample_identity,
                    }
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


def make_fake_tokenizer(max_tokens: int) -> Any:
    base = pytest.importorskip(
        "docling_core.transforms.chunker.tokenizer.base"
    )

    class FakeTokenizer(base.BaseTokenizer):
        max_tokens_value: int = 512

        def count_tokens(self, text: str) -> int:
            return len(text)

        def get_max_tokens(self) -> int:
            return self.max_tokens_value

        def get_tokenizer(self) -> Any:
            return self

        def encode(self, text: str, **kwargs: Any) -> list[int]:
            _ = kwargs
            return list(range(len(text)))

    return FakeTokenizer(max_tokens_value=max_tokens)


def patch_fake_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
    *,
    max_tokens: int,
) -> None:
    def fake_create_tokenizer(
        config: DoclingChunkingConfig,
        modules: Any,
        project_root: Path,
    ) -> tuple[Any, TokenizerInfo]:
        _ = modules, project_root
        return (
            make_fake_tokenizer(config.max_tokens),
            TokenizerInfo(
                model_name="fake-char-tokenizer",
                tokenizer_class="FakeTokenizer",
                library="fake",
                library_version="0",
                approximation=True,
                note="测试用字符计数 Tokenizer",
            ),
        )

    monkeypatch.setattr(
        docling_chunker,
        "_create_tokenizer",
        fake_create_tokenizer,
    )


def make_long_table_document(
    *,
    rows: int = 12,
    huge_cell: bool = False,
) -> Any:
    pytest.importorskip("docling")
    from docling_core.types.doc import (
        BoundingBox,
        CoordOrigin,
        ProvenanceItem,
        Size,
        TableCell,
        TableData,
    )
    from docling_core.types.doc.document import DoclingDocument
    from docling_core.types.doc.labels import DocItemLabel

    document = DoclingDocument(name="long_table")
    document.add_page(page_no=1, size=Size(width=595, height=842))
    provenance = ProvenanceItem(
        page_no=1,
        bbox=BoundingBox(
            l=60,
            t=700,
            r=540,
            b=400,
            coord_origin=CoordOrigin.TOPLEFT,
        ),
        charspan=(0, 0),
    )
    document.add_title("长表格测试制度", prov=provenance)
    document.add_text(
        label=DocItemLabel.SECTION_HEADER,
        text="一、住宿标准",
        prov=provenance,
    )
    document.add_text(
        label=DocItemLabel.TEXT,
        text="以下为住宿标准（单位：CNY 元/晚）：",
        prov=provenance,
    )
    headers = [
        "城市",
        "初级员工（P1-P3）",
        "中高级员工（P4-P6）",
        "专家级员工（P7-P8）",
    ]
    cells: list[Any] = []
    for column, header in enumerate(headers):
        cells.append(
            TableCell(
                text=header,
                start_row_offset_idx=0,
                end_row_offset_idx=1,
                start_col_offset_idx=column,
                end_col_offset_idx=column + 1,
                column_header=True,
            )
        )
    for row in range(1, rows + 1):
        values = [
            f"城市{row}",
            str(300 + row),
            str(400 + row),
            str(500 + row),
        ]
        if huge_cell and row == 1:
            values[1] = "X" * 500
        for column, value in enumerate(values):
            cells.append(
                TableCell(
                    text=value,
                    start_row_offset_idx=row,
                    end_row_offset_idx=row + 1,
                    start_col_offset_idx=column,
                    end_col_offset_idx=column + 1,
                )
            )
    document.add_table(
        data=TableData(
            num_rows=rows + 1,
            num_cols=4,
            table_cells=cells,
        ),
        prov=provenance,
    )
    return document


def test_old_markdown_chunk_jsonl_serialization_unchanged() -> None:
    chunk = Chunk(
        chunk_id="chk_0000000000000001",
        document_id="TEST-001",
        title="测试制度",
        content="制度正文",
        section="一、总则",
        section_index=0,
        version="1.0",
        effective_date=date(2026, 1, 1),
        status=DocumentStatus.ACTIVE,
        allowed_roles=[Role.EMPLOYEE],
        related_documents=[],
        source_path="data/documents/hr/TEST-001_v1.0.md",
        char_start=0,
        char_end=4,
        line_start=1,
        line_end=1,
        chunk_index=0,
        strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
        chunk_size=512,
        chunk_overlap=64,
        is_oversized=False,
    )
    dumped = chunk.model_dump(mode="json")
    assert list(dumped.keys()) == OLD_CHUNK_KEYS
    assert "source_format" not in dumped
    assert "contextualized_text" not in dumped

def test_docling_chunk_schema_requires_docling_fields() -> None:
    with pytest.raises(ValidationError):
        Chunk(
            chunk_id="chk_0000000000000001",
            document_id="TEST-001",
            title="测试制度",
            content="内容",
            version="1.0",
            effective_date=date(2026, 1, 1),
            status=DocumentStatus.ACTIVE,
            allowed_roles=[Role.EMPLOYEE],
            source_path="samples/sample.pdf",
            char_start=0,
            char_end=2,
            line_start=1,
            line_end=1,
            chunk_index=0,
            strategy=ChunkStrategy.DOCLING_HYBRID,
            chunk_size=512,
            chunk_overlap=0,
        )
    provenance = SourceProvenance(
        item_ref="#/texts/0",
        item_label="text",
        page_no=1,
        bbox=[0, 0, 1, 1],
        bbox_unit="pdf_points",
    )
    chunk = Chunk(
        chunk_id="chk_0000000000000001",
        document_id="TEST-001",
        title="测试制度",
        content="内容",
        version="1.0",
        effective_date=date(2026, 1, 1),
        status=DocumentStatus.ACTIVE,
        allowed_roles=[Role.EMPLOYEE],
        source_path="samples/sample.pdf",
        char_start=0,
        char_end=2,
        line_start=1,
        line_end=1,
        chunk_index=0,
        strategy=ChunkStrategy.DOCLING_HYBRID,
        chunk_size=512,
        chunk_overlap=0,
        source_format="pdf",
        source_file_id="pdf:samples/sample.pdf:abc",
        source_content_hash="a" * 64,
        source_content_hash_basis="source_file",
        source_item_refs=["#/texts/0"],
        provenance=[provenance],
        page_numbers=[1],
        contextualized_text="测试制度\n内容",
        tokenizer_name="fake",
        tokenizer_class="Fake",
        tokenizer_approximation=True,
        token_budget=512,
        token_count=4,
        raw_token_count=2,
        location_basis="chunk_local",
    )
    dumped = chunk.model_dump(mode="json")
    assert dumped["strategy"] == "docling_hybrid"
    assert dumped["provenance"][0]["page_no"] == 1
    assert dumped["contextualized_text"] == "测试制度\n内容"


def test_real_metadata_manifest_includes_verification_files_and_adm005_acl() -> None:
    manifest = load_metadata_manifest(MANIFEST_PATH)
    entries = {
        Path(entry.source_path).name: entry for entry in manifest.documents
    }
    assert {
        "FIN-001_travel_policy.pdf",
        "FIN-001_travel_policy_scanned.pdf",
        "FIN-001_travel_standards.xlsx",
        "HR-003_leave_policy.docx",
        "ADM-005_contract_policy.pdf",
        "FIN-002_reimbursement_policy.docx",
        "HR-001_job_level.xlsx",
    }.issubset(entries)
    assert entries["ADM-005_contract_policy.pdf"].document_id == "ADM-005"
    assert entries["ADM-005_contract_policy.pdf"].metadata_source.path.endswith(
        "ADM-005_v1.0.md"
    )
    from enterpriseagent.data_generation.quality import load_document_file

    adm005 = load_document_file(
        PROJECT_ROOT / "data" / "documents" / "admin" / "ADM-005_v1.0.md"
    )
    assert [role.value for role in adm005.metadata.allowed_roles] == [
        "manager",
        "admin",
    ]


def test_metadata_manifest_resolves_trusted_markdown_metadata(
    tmp_path: Path,
) -> None:
    make_trusted_document(
        tmp_path,
        "docs/TEST-001_v1.0.md",
        roles=[Role.MANAGER, Role.ADMIN],
        status=DocumentStatus.DRAFT,
        title="可信制度标题",
    )
    source_file = tmp_path / "samples" / "sample.pdf"
    source_file.parent.mkdir(parents=True)
    source_file.write_bytes(b"%PDF-1.4 trusted source")
    manifest_path = write_manifest(tmp_path)

    manifest = load_metadata_manifest(manifest_path, project_root=tmp_path)
    source = SourceMetadata(
        filename="sample.pdf",
        source_path="samples/sample.pdf",
        format="pdf",
        title="不可信解析标题",
        page_count=1,
    )
    resolved = resolve_business_metadata(
        manifest,
        source,
        project_root=tmp_path,
    )

    assert resolved.metadata.document_id == "TEST-001"
    assert resolved.metadata.version == "1.0"
    assert resolved.metadata.title == "可信制度标题"
    assert resolved.metadata.allowed_roles == [Role.MANAGER, Role.ADMIN]
    assert resolved.metadata.status == DocumentStatus.DRAFT
    assert resolved.metadata_source_path == "docs/TEST-001_v1.0.md"
    assert resolved.source_content_hash == hashlib.sha256(
        source_file.read_bytes()
    ).hexdigest()
    assert resolved.source_content_hash_basis == "source_file"
    assert resolved.source_file_id.startswith("pdf:samples/sample.pdf:")
    assert resolved.sample_identity == "simulated-enterprise-sample"


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("missing_entry", "缺少可信业务元数据映射"),
        ("document_id_mismatch", "document_id"),
        ("version_mismatch", "version"),
        ("missing_source_file", "物理源文件不存在"),
        ("missing_metadata_source", "可信业务元数据来源不存在"),
        ("path_traversal", "非法"),
        ("format_mismatch", "格式冲突"),
    ],
)
def test_metadata_manifest_errors_are_explicit(
    tmp_path: Path,
    case: str,
    message: str,
) -> None:
    make_trusted_document(tmp_path, "docs/TEST-001_v1.0.md")
    source_file = tmp_path / "samples" / "sample.pdf"
    source_file.parent.mkdir(parents=True)
    source_file.write_bytes(b"%PDF-1.4")
    manifest_kwargs: dict[str, Any] = {}
    if case == "missing_entry":
        manifest_path = write_manifest(
            tmp_path,
            source_path="samples/other.pdf",
        )
    elif case == "document_id_mismatch":
        manifest_path = write_manifest(tmp_path, document_id="TEST-002")
    elif case == "version_mismatch":
        manifest_path = write_manifest(tmp_path, version="2.0")
    elif case == "missing_source_file":
        manifest_path = write_manifest(tmp_path)
        source_file.unlink()
    elif case == "missing_metadata_source":
        manifest_path = write_manifest(
            tmp_path,
            metadata_path="docs/MISSING.md",
        )
    elif case == "path_traversal":
        manifest_path = write_manifest(
            tmp_path,
            metadata_path="../outside.md",
        )
    else:
        manifest_path = write_manifest(tmp_path, format_name="docx")
        manifest_kwargs = {}

    if case == "path_traversal":
        with pytest.raises(DocumentMetadataError, match=message):
            load_metadata_manifest(manifest_path, project_root=tmp_path)
        return
    manifest = load_metadata_manifest(manifest_path, project_root=tmp_path)
    source = SourceMetadata(
        filename="sample.pdf",
        source_path="samples/sample.pdf",
        format="pdf",
        title="测试",
        page_count=1,
    )
    with pytest.raises(DocumentMetadataError, match=message):
        resolve_business_metadata(
            manifest,
            source,
            project_root=tmp_path,
            **manifest_kwargs,
        )


def test_parsed_source_metadata_requires_meta_json(tmp_path: Path) -> None:
    parsed = tmp_path / "sample.json"
    parsed.write_text("{}", encoding="utf-8")
    with pytest.raises(DoclingChunkingError, match="缺少 P5.1 解析元数据"):
        load_parsed_source_metadata(parsed)

    meta = tmp_path / "sample.meta.json"
    meta.write_text(
        json.dumps(
            {
                "source": {
                    "filename": "sample.pdf",
                    "source_path": "samples/sample.pdf",
                    "format": "pdf",
                    "title": "测试制度",
                    "page_count": 2,
                    "sheet_names": [],
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded = load_parsed_source_metadata(parsed)
    assert loaded.filename == "sample.pdf"
    assert loaded.source_path == "samples/sample.pdf"
    assert loaded.format == "pdf"
    assert loaded.page_count == 2


def test_docling_chunk_id_is_stable_and_physical_source_sensitive() -> None:
    metadata = DocumentMetadata(
        document_id="TEST-001",
        title="测试制度",
        department=DepartmentId.HR,
        category=DocumentCategory.POLICY,
        version="1.0",
        effective_date=date(2026, 1, 1),
        status=DocumentStatus.ACTIVE,
        allowed_roles=[Role.EMPLOYEE],
        related_documents=[],
    )
    base = ResolvedBusinessMetadata(
        metadata=metadata,
        metadata_source_type="markdown_front_matter",
        metadata_source_path="docs/TEST-001.md",
        sample_identity="sample",
        source_path="samples/a.pdf",
        source_format="pdf",
        source_content_hash="a" * 64,
        source_content_hash_basis="source_file",
        source_file_id="pdf:samples/a.pdf:aaaaaaaaaaaaaaaa",
    )
    other = ResolvedBusinessMetadata(
        **{
            **base.__dict__,
            "source_path": "samples/b.pdf",
            "source_content_hash": "b" * 64,
            "source_file_id": "pdf:samples/b.pdf:bbbbbbbbbbbbbbbb",
        }
    )
    tokenizer = TokenizerInfo(
        model_name=DEFAULT_TOKENIZER_MODEL,
        tokenizer_class="BertTokenizerFast",
    )
    args = ("#/tables/0",)
    first = _chunk_id(
        base,
        tokenizer,
        512,
        0,
        "相同正文",
        "标题\n相同正文",
        list(args),
    )
    same = _chunk_id(
        base,
        tokenizer,
        512,
        0,
        "相同正文",
        "标题\n相同正文",
        list(args),
    )
    other_physical = _chunk_id(
        other,
        tokenizer,
        512,
        0,
        "相同正文",
        "标题\n相同正文",
        list(args),
    )
    other_budget = _chunk_id(
        base,
        tokenizer,
        256,
        0,
        "相同正文",
        "标题\n相同正文",
        list(args),
    )
    assert first == same
    assert first.startswith("chk_")
    assert len(first) == 20
    assert first != other_physical
    assert first != other_budget


def test_docling_chunker_import_does_not_load_docling() -> None:
    code = (
        "import sys\n"
        "import enterpriseagent.rag.ingestion.docling_chunker\n"
        "import enterpriseagent.api.app\n"
        "assert not [m for m in sys.modules if m == 'docling' or "
        "m.startswith('docling.') or m.startswith('docling_core')]\n"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        check=True,
    )


def test_missing_docling_dependency_has_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_import(name: str) -> Any:
        _ = name
        raise ImportError("docling not installed")

    monkeypatch.setattr(
        docling_chunker,
        "_import_docling_module",
        fail_import,
    )
    with pytest.raises(DoclingDependencyError, match="document-processing"):
        docling_chunker._load_chunking_modules()


def test_write_chunks_jsonl_with_isolated_output(tmp_path: Path) -> None:
    metadata = DocumentMetadata(
        document_id="TEST-001",
        title="测试制度",
        department=DepartmentId.HR,
        category=DocumentCategory.POLICY,
        version="1.0",
        effective_date=date(2026, 1, 1),
        status=DocumentStatus.ACTIVE,
        allowed_roles=[Role.EMPLOYEE],
        related_documents=[],
    )
    business = ResolvedBusinessMetadata(
        metadata=metadata,
        metadata_source_type="markdown_front_matter",
        metadata_source_path="docs/TEST-001.md",
        sample_identity="sample",
        source_path="samples/sample.pdf",
        source_format="pdf",
        source_content_hash="a" * 64,
        source_content_hash_basis="source_file",
        source_file_id="pdf:samples/sample.pdf:aaaaaaaaaaaaaaaa",
    )
    chunk = Chunk(
        chunk_id="chk_0000000000000001",
        document_id="TEST-001",
        title="测试制度",
        content="正文",
        section="一、总则",
        section_index=0,
        version="1.0",
        effective_date=date(2026, 1, 1),
        status=DocumentStatus.ACTIVE,
        allowed_roles=[Role.EMPLOYEE],
        source_path="samples/sample.pdf",
        char_start=0,
        char_end=2,
        line_start=1,
        line_end=1,
        chunk_index=0,
        strategy=ChunkStrategy.DOCLING_HYBRID,
        chunk_size=512,
        chunk_overlap=0,
        source_format="pdf",
        source_file_id=business.source_file_id,
        source_content_hash=business.source_content_hash,
        source_content_hash_basis=business.source_content_hash_basis,
        source_item_refs=["#/texts/0"],
        provenance=[
            SourceProvenance(
                item_ref="#/texts/0",
                item_label="text",
                page_no=1,
                bbox=[0, 0, 1, 1],
                bbox_unit="pdf_points",
            )
        ],
        page_numbers=[1],
        headings=["一、总则"],
        contextualized_text="测试制度\n一、总则\n正文",
        tokenizer_name="fake",
        tokenizer_class="Fake",
        tokenizer_approximation=True,
        token_budget=512,
        token_count=6,
        raw_token_count=2,
        sample_identity="sample",
        location_basis="chunk_local",
    )
    result = DoclingChunkingResult(
        chunks=[chunk],
        source=SourceMetadata(
            filename="sample.pdf",
            source_path="samples/sample.pdf",
            format="pdf",
            title="测试制度",
            page_count=1,
        ),
        business=business,
        tokenizer=TokenizerInfo(
            model_name="fake",
            tokenizer_class="Fake",
        ),
        stats=docling_chunker.ChunkingStats(
            chunk_count=1,
            min_token_count=6,
            max_token_count=6,
            avg_token_count=6.0,
            raw_min_token_count=2,
            raw_max_token_count=2,
            raw_avg_token_count=2.0,
            table_chunk_count=0,
            context_enhanced_chunk_count=0,
            oversized_count=0,
        ),
        duration_ms=1.0,
        merge_peers=True,
    )
    output, stats_path = write_chunks_jsonl(
        result,
        tmp_path / "chunks" / "sample.jsonl",
    )
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    loaded = Chunk.model_validate_json(lines[0])
    assert loaded.chunk_id == chunk.chunk_id
    assert loaded.contextualized_text == "测试制度\n一、总则\n正文"
    stats_payload = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats_payload["business_metadata"]["document_id"] == "TEST-001"
    assert stats_payload["physical_source"]["source_format"] == "pdf"
    assert stats_payload["chunks_file"] == "sample.jsonl"
    assert str(PROJECT_ROOT) not in stats_path.read_text(encoding="utf-8")


def test_real_hybrid_chunker_pdf_table_context_and_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pytest.importorskip("docling")
    patch_fake_tokenizer(monkeypatch, max_tokens=256)
    parsed = PARSED_DIR / "pdf_text" / "FIN-001_travel_policy.json"
    if not parsed.is_file():
        pytest.skip("需要先运行 scripts/build_multiformat_kb.py --stage parse 生成多格式解析产物")
    result = chunk_parsed_document(
        parsed,
        MANIFEST_PATH,
        config=DoclingChunkingConfig(max_tokens=256),
    )
    assert result.stats.oversized_count == 0
    assert result.stats.chunk_count >= 6
    assert all((chunk.token_count or 0) <= 256 for chunk in result.chunks)
    assert all(chunk.strategy is ChunkStrategy.DOCLING_HYBRID for chunk in result.chunks)
    assert all(chunk.document_id == "FIN-001" for chunk in result.chunks)
    assert all(chunk.version == "2.0" for chunk in result.chunks)
    assert all(
        chunk.allowed_roles == [Role.EMPLOYEE, Role.MANAGER, Role.ADMIN]
        for chunk in result.chunks
    )

    table_chunks = [
        chunk
        for chunk in result.chunks
        if any(
            provenance.item_label == "table"
            and provenance.item_ref == "#/tables/0"
            for provenance in chunk.provenance
        )
    ]
    assert len(table_chunks) >= 2
    assert result.stats.context_enhanced_chunk_count >= 1
    for chunk in table_chunks:
        assert "CNY 元/晚" in chunk.content
        assert "| 城市" in chunk.content
        assert "#/texts/4" in chunk.table_context_refs
        assert "差旅费用管理制度" not in chunk.content
        assert "差旅费用管理制度" in (chunk.contextualized_text or "")
        assert chunk.page_numbers == [1]
        assert any(
            provenance.item_ref == "#/texts/4"
            and provenance.page_no == 1
            and provenance.provenance_scope in {"doc_item", "context_item"}
            for provenance in chunk.provenance
        )
        assert any(
            provenance.provenance_scope == "table_item"
            and provenance.item_ref == "#/tables/0"
            and provenance.page_no == 1
            and provenance.bbox_unit == "pdf_points"
            for provenance in chunk.provenance
        )

    joined = "\n".join(chunk.content for chunk in table_chunks)
    for row in (
        "北京",
        "上海",
        "深圳",
        "杭州",
    ):
        assert row in joined
    for value in ("400", "550", "800", "500", "750", "650", "350", "450", "300"):
        assert value in joined
    # 验证城市与职级金额仍在同一表格 Chunk 内。
    beijing_chunk = next(chunk for chunk in table_chunks if "北京" in chunk.content)
    assert all(value in beijing_chunk.content for value in ("400", "550", "800"))
    hangzhou_chunk = next(chunk for chunk in table_chunks if "杭州" in chunk.content)
    assert all(value in hangzhou_chunk.content for value in ("300", "450", "650"))

    again = chunk_parsed_document(
        parsed,
        MANIFEST_PATH,
        config=DoclingChunkingConfig(max_tokens=256),
    )
    assert [chunk.chunk_id for chunk in result.chunks] == [
        chunk.chunk_id for chunk in again.chunks
    ]
    changed_budget = chunk_parsed_document(
        parsed,
        MANIFEST_PATH,
        config=DoclingChunkingConfig(max_tokens=512),
    )
    assert [chunk.chunk_id for chunk in result.chunks] != [
        chunk.chunk_id for chunk in changed_budget.chunks
    ]

    output, stats_path = write_chunks_jsonl(
        result,
        tmp_path / "chunks" / "pdf.jsonl",
    )
    loaded = [
        Chunk.model_validate_json(line)
        for line in output.read_text(encoding="utf-8").splitlines()
    ]
    assert len(loaded) == len(result.chunks)
    stats_text = stats_path.read_text(encoding="utf-8")
    stats_payload = json.loads(stats_text)
    assert stats_payload["business_metadata"]["document_id"] == "FIN-001"
    assert stats_payload["business_metadata"]["allowed_roles"] == [
        "employee",
        "manager",
        "admin",
    ]
    assert stats_payload["tokenizer"]["approximation"] is True
    assert stats_payload["physical_source"]["source_format"] == "pdf"
    assert str(PROJECT_ROOT) not in stats_text


def test_real_hybrid_chunker_scanned_docx_xlsx_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("docling")
    patch_fake_tokenizer(monkeypatch, max_tokens=512)
    if not (PARSED_DIR / "pdf_scanned" / "FIN-001_travel_policy_scanned.json").is_file():
        pytest.skip("需要先运行 scripts/build_multiformat_kb.py --stage parse 生成多格式解析产物")

    scanned = chunk_parsed_document(
        PARSED_DIR / "pdf_scanned" / "FIN-001_travel_policy_scanned.json",
        MANIFEST_PATH,
        config=DoclingChunkingConfig(max_tokens=512),
    )
    scanned_tables = [
        chunk
        for chunk in scanned.chunks
        if any(provenance.item_label == "table" for provenance in chunk.provenance)
    ]
    assert scanned_tables
    assert any("北京" in chunk.content and "550" in chunk.content for chunk in scanned_tables)
    assert all(
        chunk.page_numbers and chunk.source_format == "pdf"
        for chunk in scanned_tables
    )
    assert all(
        any(provenance.page_no in {1, 2} for provenance in chunk.provenance)
        for chunk in scanned_tables
    )

    docx = chunk_parsed_document(
        PARSED_DIR / "docx" / "HR-003_leave_policy.json",
        MANIFEST_PATH,
        config=DoclingChunkingConfig(max_tokens=512),
    )
    assert all(chunk.source_format == "docx" for chunk in docx.chunks)
    assert all(chunk.page_numbers == [] for chunk in docx.chunks)
    assert all(
        all(provenance.page_no is None and provenance.bbox is None for provenance in chunk.provenance)
        for chunk in docx.chunks
    )
    docx_table = next(
        chunk
        for chunk in docx.chunks
        if any(provenance.item_label == "table" for provenance in chunk.provenance)
    )
    assert "| 项目" in docx_table.content
    assert "考勤方式" in docx_table.content
    assert "考勤与请假管理制度" in docx_table.headings
    assert docx_table.section == "考勤规则"

    xlsx = chunk_parsed_document(
        PARSED_DIR / "xlsx" / "FIN-001_travel_standards.json",
        MANIFEST_PATH,
        config=DoclingChunkingConfig(max_tokens=512),
    )
    assert len(xlsx.chunks) == 3
    assert all(chunk.source_format == "xlsx" for chunk in xlsx.chunks)
    assert all(chunk.page_numbers == [] for chunk in xlsx.chunks)
    assert all(
        all(provenance.page_no is None for provenance in chunk.provenance)
        for chunk in xlsx.chunks
    )
    sheet_by_section = {chunk.section: chunk for chunk in xlsx.chunks}
    assert set(sheet_by_section) == {"住宿标准", "出差审批", "说明"}
    standard_chunk = sheet_by_section["住宿标准"]
    assert "CNY 元/晚" in standard_chunk.content
    assert "北京" in standard_chunk.content
    assert standard_chunk.source_item_refs == ["#/tables/0"]
    assert standard_chunk.contextualized_text is not None
    assert "差旅费用管理制度" in standard_chunk.contextualized_text
    assert "住宿标准" in standard_chunk.contextualized_text
    standard_provenance = standard_chunk.provenance[0]
    assert standard_provenance.sheet_name == "住宿标准"
    assert standard_provenance.sheet_index == 1
    assert standard_provenance.bbox_unit == "cell_index"
    assert standard_provenance.cell_range == "A1:E5"
    approval_chunk = sheet_by_section["出差审批"]
    assert approval_chunk.provenance[0].sheet_name == "出差审批"
    assert approval_chunk.provenance[0].cell_range == "A1:B4"
    note_chunk = sheet_by_section["说明"]
    assert note_chunk.provenance[0].sheet_name == "说明"
    assert note_chunk.provenance[0].cell_range == "A1"


def test_long_table_split_preserves_rows_header_and_unit_context(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pytest.importorskip("docling")
    make_trusted_document(tmp_path, "docs/TEST-001_v1.0.md")
    source_file = tmp_path / "samples" / "long.pdf"
    source_file.parent.mkdir(parents=True)
    source_file.write_bytes(b"%PDF-1.4 long table")
    manifest_path = write_manifest(tmp_path, source_path="samples/long.pdf")
    manifest = load_metadata_manifest(manifest_path, project_root=tmp_path)
    source = SourceMetadata(
        filename="long.pdf",
        source_path="samples/long.pdf",
        format="pdf",
        title="长表格测试制度",
        page_count=1,
    )
    patch_fake_tokenizer(monkeypatch, max_tokens=400)
    document = make_long_table_document(rows=12)

    result = chunk_docling_document(
        document,
        source,
        manifest,
        config=DoclingChunkingConfig(max_tokens=400),
        project_root=tmp_path,
    )

    assert result.stats.chunk_count >= 2
    assert result.stats.oversized_count == 0
    assert all((chunk.token_count or 0) <= 400 for chunk in result.chunks)
    table_chunks = [
        chunk
        for chunk in result.chunks
        if any(provenance.item_label == "table" for provenance in chunk.provenance)
    ]
    assert len(table_chunks) >= 2
    for chunk in table_chunks:
        assert "| 城市" in chunk.content
        assert "CNY 元/晚" in chunk.content
        assert "#/texts/2" in chunk.table_context_refs
        assert chunk.page_numbers == [1]
        assert any(
            provenance.item_ref == "#/texts/2"
            and provenance.provenance_scope in {"doc_item", "context_item"}
            for provenance in chunk.provenance
        )
    all_table_text = "\n".join(chunk.content for chunk in table_chunks)
    for row in range(1, 13):
        assert len(
            re.findall(rf"\|\s*城市{row}\s*\|", all_table_text)
        ) == 1
        for value in (300 + row, 400 + row, 500 + row):
            assert len(
                re.findall(rf"(?<!\d){value}(?!\d)", all_table_text)
            ) == 1


def test_single_cell_over_budget_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pytest.importorskip("docling")
    make_trusted_document(tmp_path, "docs/TEST-001_v1.0.md")
    source_file = tmp_path / "samples" / "huge.pdf"
    source_file.parent.mkdir(parents=True)
    source_file.write_bytes(b"%PDF-1.4 huge cell")
    manifest = load_metadata_manifest(
        write_manifest(tmp_path, source_path="samples/huge.pdf"),
        project_root=tmp_path,
    )
    source = SourceMetadata(
        filename="huge.pdf",
        source_path="samples/huge.pdf",
        format="pdf",
        title="长表格测试制度",
        page_count=1,
    )
    patch_fake_tokenizer(monkeypatch, max_tokens=120)
    with pytest.raises(DoclingChunkingError, match="单元格超过 Token Budget"):
        chunk_docling_document(
            make_long_table_document(rows=1, huge_cell=True),
            source,
            manifest,
            config=DoclingChunkingConfig(max_tokens=120),
            project_root=tmp_path,
        )
