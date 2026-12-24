"""P5.1 多格式文档解析、导出与来源元数据回归测试。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from enterpriseagent.rag.ingestion import docling_parser
from enterpriseagent.rag.ingestion.docling_parser import (
    DoclingDependencyError,
    DocumentParseError,
    ParseOptions,
    ParseStatus,
    PdfTextLayerInfo,
    UnsupportedDocumentFormatError,
    detect_document_format,
    export_parsed_document,
    inspect_docling_document,
    load_docling_document,
    parse_document,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "data" / "document_samples" / "source"


class FakePdfOptions:
    instances: ClassVar[list[FakePdfOptions]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        FakePdfOptions.instances.append(self)


class FakeOcrOptions:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class FakeAcceleratorOptions:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class FakePdfFormatOption:
    def __init__(self, pipeline_options: Any = None) -> None:
        self.pipeline_options = pipeline_options


class FakeDocument:
    def __init__(
        self,
        *,
        markdown: str = "## 标题\n\n正文",
        texts: list[Any] | None = None,
        tables: list[Any] | None = None,
        pictures: list[Any] | None = None,
        groups: list[Any] | None = None,
        pages: list[Any] | None = None,
        name: str = "fake",
        origin: Any | None = None,
    ) -> None:
        self.markdown = markdown
        self.texts = texts if texts is not None else [
            SimpleNamespace(label="title", text="测试文档标题")
        ]
        self.tables = tables or []
        self.pictures = pictures or []
        self.groups = groups or []
        self.pages = pages or []
        self.name = name
        self.origin = origin
        self.saved_json_path: Path | None = None
        self.saved_image_mode: Any = None

    def export_to_markdown(self) -> str:
        return self.markdown

    def save_as_json(
        self,
        filename: str | Path,
        *,
        image_mode: Any = None,
        ensure_ascii: bool = True,
        **_: Any,
    ) -> None:
        self.saved_json_path = Path(filename)
        self.saved_image_mode = image_mode
        Path(filename).write_text(
            json.dumps(
                {"schema_name": "DoclingDocument", "fake": True},
                ensure_ascii=ensure_ascii,
            ),
            encoding="utf-8",
        )


def make_fake_modules(
    conversion: Any,
    *,
    converter_calls: list[dict[str, Any]] | None = None,
) -> SimpleNamespace:
    class FakeDocumentConverter:
        def __init__(
            self,
            *,
            allowed_formats: list[Any] | None = None,
            format_options: dict[Any, Any] | None = None,
            show_progress: bool = False,
        ) -> None:
            if converter_calls is not None:
                converter_calls.append(
                    {
                        "allowed_formats": allowed_formats,
                        "format_options": format_options,
                        "show_progress": show_progress,
                    }
                )

        def convert(self, path: Path, raises_on_error: bool = True) -> Any:
            _ = path, raises_on_error
            return conversion

    class FakeDoclingDocument:
        @classmethod
        def load_from_json(cls, path: Path) -> Any:
            _ = path
            return FakeDocument(name="loaded")

    return SimpleNamespace(
        DocumentConverter=FakeDocumentConverter,
        PdfFormatOption=FakePdfFormatOption,
        InputFormat=SimpleNamespace(PDF="pdf", DOCX="docx", XLSX="xlsx"),
        ConversionStatus=SimpleNamespace(
            FAILURE="failure",
            SKIPPED="skipped",
            SUCCESS="success",
            PARTIAL_SUCCESS="partial_success",
        ),
        PdfPipelineOptions=FakePdfOptions,
        RapidOcrOptions=FakeOcrOptions,
        AcceleratorOptions=FakeAcceleratorOptions,
        ImageRefMode=SimpleNamespace(PLACEHOLDER="placeholder"),
        DoclingDocument=FakeDoclingDocument,
    )


def make_conversion(
    document: Any | None,
    *,
    status: str = "success",
    errors: list[Any] | None = None,
) -> Any:
    return SimpleNamespace(
        status=status,
        document=document,
        errors=errors or [],
    )


def write_markdown(path: Path, *, front_matter: bool = True) -> None:
    if front_matter:
        path.write_text(
            "---\n"
            "document_id: TEST-001\n"
            "title: 测试制度\n"
            "department: hr\n"
            "category: policy\n"
            "version: '1.0'\n"
            "effective_date: '2026-01-01'\n"
            "status: active\n"
            "allowed_roles:\n"
            "- employee\n"
            "related_documents: []\n"
            "---\n\n"
            "# 测试制度\n\n## 总则\n\n测试正文。\n",
            encoding="utf-8",
        )
    else:
        path.write_text("# 纯 Markdown\n\n正文。\n", encoding="utf-8")


def test_detect_supported_and_unsupported_formats(tmp_path: Path) -> None:
    assert detect_document_format(Path("a.PDF")) == "pdf"
    assert detect_document_format(Path("a.docx")) == "docx"
    assert detect_document_format(Path("a.xlsx")) == "xlsx"
    assert detect_document_format(Path("a.md")) == "markdown"
    with pytest.raises(UnsupportedDocumentFormatError):
        detect_document_format(Path("a.txt"))


def test_parse_options_validation() -> None:
    with pytest.raises(ValueError):
        ParseOptions(ocr_mode="bad")
    with pytest.raises(ValueError):
        ParseOptions(device="tpu")
    with pytest.raises(ValueError):
        ParseOptions(num_threads=0)
    with pytest.raises(ValueError):
        ParseOptions(ocr_lang=())


def test_markdown_uses_existing_loader_path(tmp_path: Path) -> None:
    path = tmp_path / "TEST-001_v1.0.md"
    write_markdown(path)
    original = path.read_text(encoding="utf-8")

    result = parse_document(path)

    assert result.status is ParseStatus.SUCCESS
    assert result.source.format == "markdown"
    assert result.source.title == "测试制度"
    assert result.source.source_path == path.name
    assert result.docling_document is None
    assert result.document_metadata is not None
    assert result.document_metadata["document_id"] == "TEST-001"
    assert result.markdown == original
    assert result.warnings == []


def test_plain_markdown_without_front_matter_warns(tmp_path: Path) -> None:
    path = tmp_path / "plain.md"
    write_markdown(path, front_matter=False)

    result = parse_document(path)

    assert result.status is ParseStatus.SUCCESS
    assert result.source.title == "纯 Markdown"
    assert result.document_metadata is None
    assert result.warnings
    assert "Front Matter" in result.warnings[0]


def test_empty_markdown_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.md"
    path.write_text("   \n", encoding="utf-8")
    with pytest.raises(DocumentParseError):
        parse_document(path)


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_document(tmp_path / "missing.pdf")


def test_missing_docling_dependency_has_clear_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.4")

    def fail_import(name: str) -> Any:
        _ = name
        raise ImportError("docling not installed")

    monkeypatch.setattr(
        docling_parser,
        "_import_docling_module",
        fail_import,
    )
    with pytest.raises(DoclingDependencyError, match="document-processing"):
        parse_document(path)


def test_parser_and_api_import_do_not_load_docling() -> None:
    code = (
        "import sys\n"
        "import enterpriseagent.rag.ingestion.docling_parser\n"
        "import enterpriseagent.rag.ingestion.loader\n"
        "import enterpriseagent.rag.ingestion.chunker\n"
        "import enterpriseagent.api.app\n"
        "assert not [m for m in sys.modules if m == 'docling' or "
        "m.startswith('docling.') or m.startswith('docling_core')]\n"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        check=True,
    )


def test_pdf_parse_uses_docling_options_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    FakePdfOptions.instances.clear()
    path = tmp_path / "policy.pdf"
    path.write_bytes(b"%PDF-1.4")
    document = FakeDocument(
        markdown="## 住宿标准\n\n| 城市 | 金额 |\n| --- | --- |\n| 北京 | 400 |\n",
        texts=[
            SimpleNamespace(label="section_header", text="差旅费用管理制度"),
            SimpleNamespace(label="section_header", text="一、制度目的"),
            SimpleNamespace(label="text", text="正文"),
        ],
        tables=[SimpleNamespace(label="table")],
        pages=[SimpleNamespace(page_no=1), SimpleNamespace(page_no=2)],
        origin=SimpleNamespace(
            filename="/tmp/absolute/policy.pdf",
            mimetype="application/pdf",
            binary_hash=123,
        ),
    )
    converter_calls: list[dict[str, Any]] = []
    modules = make_fake_modules(
        make_conversion(document),
        converter_calls=converter_calls,
    )
    monkeypatch.setattr(docling_parser, "_load_docling_modules", lambda: modules)
    monkeypatch.setattr(
        docling_parser,
        "probe_pdf_text_layer",
        lambda _: PdfTextLayerInfo(
            page_count=2,
            text_chars=0,
            pages_with_text=0,
        ),
    )

    result = parse_document(
        path,
        ParseOptions(ocr_mode="auto", ocr_lang=("ch",), device="cpu"),
    )

    assert result.status is ParseStatus.SUCCESS
    assert result.source.format == "pdf"
    assert result.source.title == "差旅费用管理制度"
    assert result.source.source_path == "policy.pdf"
    assert result.source.page_count == 2
    assert result.source.pdf_text_layer == {
        "page_count": 2,
        "text_chars": 0,
        "pages_with_text": 0,
        "has_text_layer": False,
    }
    assert result.source.docling_origin is not None
    assert result.source.docling_origin["filename"] == "policy.pdf"
    assert result.ocr_used is True
    assert result.stats.text_count == 3
    assert result.stats.table_count == 1
    assert result.stats.page_count == 2
    assert result.docling_document is document
    assert converter_calls[0]["allowed_formats"] == ["pdf"]
    pdf_options = FakePdfOptions.instances[0].kwargs
    assert pdf_options["do_ocr"] is True
    assert pdf_options["do_table_structure"] is True
    assert pdf_options["do_picture_classification"] is False
    assert pdf_options["do_picture_description"] is False
    assert pdf_options["ocr_options"].kwargs["lang"] == ["ch"]
    assert pdf_options["ocr_options"].kwargs["backend"] == "onnxruntime"
    assert pdf_options["accelerator_options"].kwargs["device"] == "cpu"


def test_text_pdf_does_not_mark_ocr_used(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "text.pdf"
    path.write_bytes(b"%PDF-1.4")
    document = FakeDocument(pages=[SimpleNamespace(page_no=1)])
    modules = make_fake_modules(make_conversion(document))
    monkeypatch.setattr(docling_parser, "_load_docling_modules", lambda: modules)
    monkeypatch.setattr(
        docling_parser,
        "probe_pdf_text_layer",
        lambda _: PdfTextLayerInfo(
            page_count=1,
            text_chars=100,
            pages_with_text=1,
        ),
    )

    result = parse_document(path)

    assert result.ocr_used is False
    assert result.status is ParseStatus.SUCCESS


@pytest.mark.parametrize("suffix", [".docx", ".xlsx"])
def test_docx_and_xlsx_parse_keep_source_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    suffix: str,
) -> None:
    path = tmp_path / f"sample{suffix}"
    path.write_bytes(b"fake")
    sheet_group = SimpleNamespace(label="sheet", name="住宿标准")
    other_group = SimpleNamespace(label="sheet", name="出差审批")
    document = FakeDocument(
        markdown="| 城市 | 金额 |\n| --- | --- |\n| 北京 | 400 |\n",
        texts=[],
        tables=[SimpleNamespace(label="table")],
        groups=[sheet_group, other_group],
        pages=[SimpleNamespace(page_no=1), SimpleNamespace(page_no=2)],
    )
    modules = make_fake_modules(make_conversion(document))
    monkeypatch.setattr(docling_parser, "_load_docling_modules", lambda: modules)

    result = parse_document(path)

    assert result.status is ParseStatus.SUCCESS
    assert result.source.format == suffix.lstrip(".")
    assert result.source.sheet_names == ["住宿标准", "出差审批"]
    assert result.source.page_count == 2
    assert result.stats.table_count == 1
    assert result.ocr_used is False


def test_partial_success_is_reported(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "partial.docx"
    path.write_bytes(b"fake")
    document = FakeDocument()
    conversion = make_conversion(
        document,
        status="partial_success",
        errors=[SimpleNamespace(message="page 2 failed")],
    )
    modules = make_fake_modules(conversion)
    monkeypatch.setattr(docling_parser, "_load_docling_modules", lambda: modules)

    result = parse_document(path)

    assert result.status is ParseStatus.PARTIAL
    assert any("partial_success" in warning for warning in result.warnings)
    assert "page 2 failed" in result.warnings


def test_failure_and_empty_results_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "bad.docx"
    path.write_bytes(b"fake")
    modules = make_fake_modules(
        make_conversion(
            None,
            status="failure",
            errors=[SimpleNamespace(message="broken document")],
        )
    )
    monkeypatch.setattr(docling_parser, "_load_docling_modules", lambda: modules)
    with pytest.raises(DocumentParseError, match="broken document"):
        parse_document(path)

    empty_markdown = FakeDocument(markdown="   \n")
    modules = make_fake_modules(make_conversion(empty_markdown))
    monkeypatch.setattr(docling_parser, "_load_docling_modules", lambda: modules)
    with pytest.raises(DocumentParseError, match="解析结果为空"):
        parse_document(path)

    no_elements = FakeDocument(texts=[], tables=[])
    modules = make_fake_modules(make_conversion(no_elements))
    monkeypatch.setattr(docling_parser, "_load_docling_modules", lambda: modules)
    with pytest.raises(DocumentParseError, match="不包含任何文档元素"):
        parse_document(path)


def test_export_docling_artifacts_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "sample.pdf"
    source.write_bytes(b"%PDF-1.4")
    document = FakeDocument(
        markdown="## 标题\n\n正文\n",
        texts=[
            SimpleNamespace(label="title", text="测试制度"),
            SimpleNamespace(label="text", text="正文"),
        ],
        tables=[SimpleNamespace(label="table")],
        pages=[SimpleNamespace(page_no=1)],
    )
    modules = make_fake_modules(make_conversion(document))
    monkeypatch.setattr(docling_parser, "_load_docling_modules", lambda: modules)
    monkeypatch.setattr(
        docling_parser,
        "probe_pdf_text_layer",
        lambda _: PdfTextLayerInfo(1, 10, 1),
    )
    result = parse_document(source)
    output_dir = tmp_path / "out"

    artifacts = export_parsed_document(result, output_dir)

    assert artifacts.markdown_path.read_text(encoding="utf-8") == (
        "## 标题\n\n正文\n"
    )
    assert artifacts.json_path.exists()
    assert json.loads(artifacts.json_path.read_text(encoding="utf-8"))[
        "schema_name"
    ] == "DoclingDocument"
    assert document.saved_image_mode == "placeholder"
    metadata = json.loads(
        artifacts.metadata_path.read_text(encoding="utf-8")
    )
    assert metadata["status"] == "success"
    assert metadata["source"]["filename"] == "sample.pdf"
    assert metadata["source"]["source_path"] == "sample.pdf"
    assert metadata["stats"]["table_count"] == 1
    assert metadata["artifacts"]["markdown"] == "sample.md"
    assert str(tmp_path) not in artifacts.metadata_path.read_text(
        encoding="utf-8"
    )


def test_export_markdown_artifacts(tmp_path: Path) -> None:
    source = tmp_path / "TEST-001_v1.0.md"
    write_markdown(source)
    result = parse_document(source)
    artifacts = export_parsed_document(result, tmp_path / "out")

    payload = json.loads(artifacts.json_path.read_text(encoding="utf-8"))
    assert payload["format"] == "markdown"
    assert payload["document_metadata"]["document_id"] == "TEST-001"
    metadata = json.loads(
        artifacts.metadata_path.read_text(encoding="utf-8")
    )
    assert metadata["source"]["format"] == "markdown"
    assert artifacts.markdown_path.read_text(encoding="utf-8").startswith(
        "---\n"
    )


def test_load_and_inspect_docling_document(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    json_path = tmp_path / "doc.json"
    json_path.write_text("{}", encoding="utf-8")
    modules = make_fake_modules(make_conversion(FakeDocument()))
    monkeypatch.setattr(docling_parser, "_load_docling_modules", lambda: modules)
    loaded = load_docling_document(json_path)
    assert loaded.name == "loaded"

    bbox = SimpleNamespace(l=1.0, t=2.0, r=3.0, b=4.0, coord_origin="top_left")
    provenance = SimpleNamespace(page_no=1, bbox=bbox, charspan=(0, 2))
    text_item = SimpleNamespace(
        self_ref="#/texts/0",
        label=SimpleNamespace(value="title"),
        text="标题",
        prov=[provenance],
    )
    cell = SimpleNamespace(text="北京")
    table_data = SimpleNamespace(
        num_rows=1,
        num_cols=1,
        grid=[[cell]],
    )
    table_item = SimpleNamespace(
        self_ref="#/tables/0",
        label=SimpleNamespace(value="table"),
        data=table_data,
        prov=[provenance],
        export_to_markdown=lambda _doc: "| 北京 |",
    )
    page = SimpleNamespace(
        page_no=1,
        size=SimpleNamespace(width=595.0, height=842.0),
    )
    group = SimpleNamespace(
        self_ref="#/groups/0",
        label=SimpleNamespace(value="sheet"),
        name="住宿标准",
    )
    fake_document = SimpleNamespace(
        name="测试",
        origin=SimpleNamespace(
            filename="sample.xlsx",
            mimetype="application/vnd.ms-excel",
            binary_hash=1,
        ),
        pages={1: page},
        texts=[text_item],
        tables=[table_item],
        pictures=[],
        groups=[group],
    )

    summary = inspect_docling_document(fake_document)

    assert summary["sheet_names"] == ["住宿标准"]
    assert summary["pages"][0]["page_no"] == 1
    assert summary["texts"][0]["label"] == "title"
    assert summary["texts"][0]["text"] == "标题"
    assert summary["texts"][0]["provenance"][0]["page_no"] == 1
    assert summary["texts"][0]["provenance"][0]["bbox"]["l"] == 1.0
    assert summary["tables"][0]["rows"] == [["北京"]]
    assert summary["tables"][0]["num_rows"] == 1


def test_real_sample_files_exist_and_scanned_pdf_has_no_text_layer() -> None:
    pypdfium2 = pytest.importorskip("pypdfium2")
    _ = pypdfium2
    assert SAMPLE_DIR.is_dir()
    expected = {
        "FIN-001_travel_policy.pdf",
        "HR-003_leave_policy.docx",
        "FIN-001_travel_standards.xlsx",
        "FIN-001_travel_policy_scanned.pdf",
        "ADM-005_contract_policy.pdf",
        "FIN-002_reimbursement_policy.docx",
        "HR-001_job_level.xlsx",
        "README.md",
    }
    assert expected.issubset({path.name for path in SAMPLE_DIR.iterdir()})
    text_info = docling_parser.probe_pdf_text_layer(
        SAMPLE_DIR / "FIN-001_travel_policy.pdf"
    )
    scanned_info = docling_parser.probe_pdf_text_layer(
        SAMPLE_DIR / "FIN-001_travel_policy_scanned.pdf"
    )
    assert text_info.has_text_layer is True
    assert text_info.page_count == 2
    assert scanned_info.has_text_layer is False
    assert scanned_info.text_chars == 0
