"""P5.1 多格式文档解析：Docling 封装、导出与来源元数据。

Markdown 继续沿用现有 ``loader.py`` 路径；PDF/DOCX/XLSX 通过可选依赖
Docling 按需解析。本模块顶层不导入 ``docling``，未安装可选依赖时不会影响
原有 Markdown、RAG 与 Agent 功能。
"""

from __future__ import annotations

import importlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

FORMAT_BY_SUFFIX: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".xlsx": "xlsx",
    ".md": "markdown",
    ".markdown": "markdown",
}
DOCLING_FORMATS = frozenset({"pdf", "docx", "xlsx"})
PROJECT_ROOT = Path(__file__).resolve().parents[4]


class ParseStatus(StrEnum):
    """解析状态。部分成功不会被伪装为完全成功。"""

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


class DocumentParseError(RuntimeError):
    """文档不存在、解析失败或解析结果为空。"""


class UnsupportedDocumentFormatError(ValueError):
    """输入文件扩展名不在 P5.1 支持范围内。"""


class DoclingDependencyError(RuntimeError):
    """可选文档处理依赖未安装。"""


@dataclass(frozen=True)
class ParseOptions:
    """Docling 解析选项。"""

    ocr_mode: str = "auto"
    ocr_lang: tuple[str, ...] = ("ch",)
    device: str = "cpu"
    num_threads: int = 4
    artifacts_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.ocr_mode not in {"auto", "off", "force"}:
            raise ValueError("ocr_mode 必须是 auto、off 或 force")
        if self.device not in {"cpu", "cuda", "auto"}:
            raise ValueError("device 必须是 cpu、cuda 或 auto")
        if self.num_threads <= 0:
            raise ValueError("num_threads 必须大于 0")
        if not self.ocr_lang:
            raise ValueError("ocr_lang 不能为空")


@dataclass(frozen=True)
class PdfTextLayerInfo:
    """PDF 可直接提取的文字层探测结果。"""

    page_count: int
    text_chars: int
    pages_with_text: int

    @property
    def has_text_layer(self) -> bool:
        return self.text_chars > 0


@dataclass(frozen=True)
class SourceMetadata:
    """解析阶段可可靠获得的原始文档来源信息。"""

    filename: str
    source_path: str
    format: str
    title: str | None
    page_count: int | None = None
    sheet_names: list[str] = field(default_factory=list)
    pdf_text_layer: dict[str, Any] | None = None
    docling_origin: dict[str, Any] | None = None


@dataclass(frozen=True)
class ParseStats:
    """DoclingDocument 元素统计。"""

    element_count: int = 0
    text_count: int = 0
    table_count: int = 0
    picture_count: int = 0
    group_count: int = 0
    section_header_count: int = 0
    page_count: int | None = None
    label_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    """统一解析结果；Docling 格式保留原生 DoclingDocument。"""

    source: SourceMetadata
    status: ParseStatus
    markdown: str
    docling_document: Any | None
    stats: ParseStats
    duration_ms: float
    ocr_used: bool = False
    warnings: list[str] = field(default_factory=list)
    document_metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class ExportedArtifacts:
    """导出产物路径。"""

    markdown_path: Path
    json_path: Path
    metadata_path: Path


def detect_document_format(path: Path) -> str:
    """按扩展名识别支持格式；不支持时明确报错。"""

    suffix = Path(path).suffix.lower()
    document_format = FORMAT_BY_SUFFIX.get(suffix)
    if document_format is None:
        supported = ", ".join(sorted(FORMAT_BY_SUFFIX))
        raise UnsupportedDocumentFormatError(
            f"不支持的文件格式：{suffix or '<无扩展名>'}；支持：{supported}"
        )
    return document_format


def _import_docling_module(name: str) -> Any:
    """便于测试替换的按需导入入口。"""

    return importlib.import_module(name)


def _load_docling_modules() -> SimpleNamespace:
    """仅在真正解析非 Markdown 文档时导入 Docling。"""

    try:
        converter_module = _import_docling_module("docling.document_converter")
        base_models = _import_docling_module("docling.datamodel.base_models")
        document_module = _import_docling_module("docling.datamodel.document")
        pipeline_options = _import_docling_module(
            "docling.datamodel.pipeline_options"
        )
        core_base = _import_docling_module("docling_core.types.doc.base")
        core_document = _import_docling_module(
            "docling_core.types.doc.document"
        )
    except ImportError as exc:
        raise DoclingDependencyError(
            "未安装 Docling 可选依赖，请执行："
            "uv sync --locked --extra document-processing"
        ) from exc
    return SimpleNamespace(
        DocumentConverter=converter_module.DocumentConverter,
        PdfFormatOption=converter_module.PdfFormatOption,
        InputFormat=base_models.InputFormat,
        ConversionStatus=document_module.ConversionStatus,
        PdfPipelineOptions=pipeline_options.PdfPipelineOptions,
        RapidOcrOptions=pipeline_options.RapidOcrOptions,
        AcceleratorOptions=pipeline_options.AcceleratorOptions,
        ImageRefMode=core_base.ImageRefMode,
        DoclingDocument=core_document.DoclingDocument,
    )


def _display_source_path(path: Path) -> str:
    """保留项目内相对路径；项目外只保留文件名，避免泄露绝对路径。"""

    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def probe_pdf_text_layer(path: Path) -> PdfTextLayerInfo:
    """用 pypdfium2 探测 PDF 是否包含可直接提取的正文文字层。"""

    try:
        pypdfium2 = _import_docling_module("pypdfium2")
    except ImportError as exc:
        raise DoclingDependencyError(
            "缺少 pypdfium2，无法探测 PDF 文字层"
        ) from exc

    try:
        pdf = pypdfium2.PdfDocument(str(path))
    except Exception as exc:
        raise DocumentParseError(f"无法读取 PDF：{exc}") from exc

    page_count = len(pdf)
    text_chars = 0
    pages_with_text = 0
    try:
        for index in range(page_count):
            page = pdf[index]
            try:
                text_page = page.get_textpage()
                try:
                    text = text_page.get_text_range() or ""
                finally:
                    text_page.close()
            finally:
                page.close()
            stripped = text.strip()
            if stripped:
                pages_with_text += 1
                text_chars += len(stripped)
    finally:
        pdf.close()
    return PdfTextLayerInfo(
        page_count=page_count,
        text_chars=text_chars,
        pages_with_text=pages_with_text,
    )


def _build_pdf_options(
    options: ParseOptions,
    modules: SimpleNamespace,
) -> Any:
    """构造 PDF Pipeline：启用布局、表格结构，OCR 仅使用 RapidOCR。"""

    kwargs: dict[str, Any] = {
        "do_ocr": options.ocr_mode != "off",
        "do_table_structure": True,
        "do_picture_classification": False,
        "do_picture_description": False,
        "do_chart_extraction": False,
        "do_formula_enrichment": False,
        "do_code_enrichment": False,
        "generate_page_images": False,
        "generate_picture_images": False,
        "accelerator_options": modules.AcceleratorOptions(
            device=options.device,
            num_threads=options.num_threads,
        ),
    }
    if options.ocr_mode != "off":
        kwargs["ocr_options"] = modules.RapidOcrOptions(
            lang=list(options.ocr_lang),
            backend="onnxruntime",
            model_size="small",
            force_full_page_ocr=options.ocr_mode == "force",
        )
    if options.artifacts_dir is not None:
        kwargs["artifacts_path"] = Path(options.artifacts_dir)
    return modules.PdfPipelineOptions(**kwargs)


def _create_converter(
    document_format: str,
    options: ParseOptions,
    modules: SimpleNamespace,
) -> Any:
    if document_format == "pdf":
        pdf_option = modules.PdfFormatOption(
            pipeline_options=_build_pdf_options(options, modules)
        )
        return modules.DocumentConverter(
            allowed_formats=[modules.InputFormat.PDF],
            format_options={modules.InputFormat.PDF: pdf_option},
            show_progress=False,
        )
    if document_format == "docx":
        return modules.DocumentConverter(
            allowed_formats=[modules.InputFormat.DOCX],
            show_progress=False,
        )
    if document_format == "xlsx":
        return modules.DocumentConverter(
            allowed_formats=[modules.InputFormat.XLSX],
            show_progress=False,
        )
    raise UnsupportedDocumentFormatError(f"Docling 不支持格式：{document_format}")


def _enum_value(value: Any) -> str:
    return str(getattr(value, "value", value))


def _extract_title(document: Any, fallback: str) -> str:
    first_heading: str | None = None
    for item in getattr(document, "texts", []) or []:
        label = _enum_value(getattr(item, "label", ""))
        text = str(getattr(item, "text", "") or "").strip()
        if not text:
            continue
        if label == "title":
            return text
        if (
            first_heading is None
            and label == "section_header"
            and not re.match(r"^[一二三四五六七八九十百]+[、.．]", text)
        ):
            first_heading = text
    name = str(getattr(document, "name", "") or "").strip()
    return first_heading or name or fallback


def _extract_sheet_names(document: Any) -> list[str]:
    names: list[str] = []
    for group in getattr(document, "groups", []) or []:
        if _enum_value(getattr(group, "label", "")) != "sheet":
            continue
        name = str(getattr(group, "name", "") or "").strip()
        if name and name not in names:
            names.append(name)
    return names


def _collect_stats(document: Any) -> ParseStats:
    texts = list(getattr(document, "texts", []) or [])
    tables = list(getattr(document, "tables", []) or [])
    pictures = list(getattr(document, "pictures", []) or [])
    groups = list(getattr(document, "groups", []) or [])
    pages = list(getattr(document, "pages", {}) or {})
    label_counts: dict[str, int] = {}
    for item in [*texts, *tables, *pictures]:
        label = _enum_value(getattr(item, "label", ""))
        if label:
            label_counts[label] = label_counts.get(label, 0) + 1
    return ParseStats(
        element_count=len(texts) + len(tables) + len(pictures),
        text_count=len(texts),
        table_count=len(tables),
        picture_count=len(pictures),
        group_count=len(groups),
        section_header_count=label_counts.get("section_header", 0),
        page_count=len(pages) if pages else None,
        label_counts=dict(sorted(label_counts.items())),
    )


def _origin_metadata(document: Any, path: Path) -> dict[str, Any] | None:
    origin = getattr(document, "origin", None)
    if origin is None:
        return None
    filename = str(getattr(origin, "filename", "") or "").strip()
    if filename:
        filename = Path(filename).name
    return {
        "filename": filename or path.name,
        "mimetype": str(getattr(origin, "mimetype", "") or ""),
        "binary_hash": str(getattr(origin, "binary_hash", "") or ""),
    }


def _conversion_errors(conversion: Any) -> list[str]:
    messages: list[str] = []
    for error in getattr(conversion, "errors", []) or []:
        message = getattr(error, "message", None)
        if message is None:
            message = str(error)
        text = str(message).strip()
        if text:
            messages.append(text)
    return messages


def _parse_markdown(path: Path, started: float) -> ParsedDocument:
    from enterpriseagent.data_generation.quality import (
        parse_markdown_document,
    )

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DocumentParseError(f"无法读取 Markdown 文件：{exc}") from exc
    if not text.strip():
        raise DocumentParseError("Markdown 文档内容为空")

    metadata: dict[str, Any] | None = None
    title: str | None = None
    warnings: list[str] = []
    if text.startswith("---\n"):
        try:
            document = parse_markdown_document(text)
        except (ValueError, TypeError, OSError) as exc:
            raise DocumentParseError(f"Markdown Front Matter 解析失败：{exc}") from exc
        metadata = document.metadata.model_dump(mode="json")
        title = document.metadata.title
    else:
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip() or None
                break
        title = title or path.stem
        warnings.append(
            "Markdown 缺少 YAML Front Matter，按纯 Markdown 导出；"
            "未进入现有企业文档校验"
        )

    duration_ms = (time.perf_counter() - started) * 1000
    return ParsedDocument(
        source=SourceMetadata(
            filename=path.name,
            source_path=_display_source_path(path),
            format="markdown",
            title=title,
        ),
        status=ParseStatus.SUCCESS,
        markdown=text,
        docling_document=None,
        stats=ParseStats(),
        duration_ms=duration_ms,
        ocr_used=False,
        warnings=warnings,
        document_metadata=metadata,
    )


def parse_document(
    input_path: Path | str,
    options: ParseOptions | None = None,
) -> ParsedDocument:
    """解析单个文档：Markdown 走现有路径，PDF/DOCX/XLSX 走 Docling。"""

    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在：{path}")
    if not path.is_file():
        raise DocumentParseError(f"输入路径不是文件：{path}")
    document_format = detect_document_format(path)
    started = time.perf_counter()
    effective_options = options or ParseOptions()

    if document_format == "markdown":
        return _parse_markdown(path, started)

    modules = _load_docling_modules()
    pdf_text_layer: PdfTextLayerInfo | None = None
    if document_format == "pdf":
        pdf_text_layer = probe_pdf_text_layer(path)

    try:
        converter = _create_converter(
            document_format,
            effective_options,
            modules,
        )
        conversion = converter.convert(path, raises_on_error=False)
    except Exception as exc:
        if isinstance(exc, (DoclingDependencyError, DocumentParseError)):
            raise
        raise DocumentParseError(f"Docling 解析失败：{exc}") from exc

    conversion_status = _enum_value(getattr(conversion, "status", ""))
    error_messages = _conversion_errors(conversion)
    if conversion_status in {"failure", "skipped"}:
        detail = "；".join(error_messages) or conversion_status
        raise DocumentParseError(f"Docling 解析失败：{detail}")
    if conversion_status not in {"success", "partial_success"}:
        detail = "；".join(error_messages) or conversion_status
        raise DocumentParseError(f"Docling 返回非预期状态：{detail}")

    document = getattr(conversion, "document", None)
    if document is None:
        raise DocumentParseError("Docling 未返回 DoclingDocument")

    try:
        markdown = document.export_to_markdown()
    except Exception as exc:
        raise DocumentParseError(f"Docling Markdown 导出失败：{exc}") from exc
    if not isinstance(markdown, str) or not markdown.strip():
        raise DocumentParseError("解析结果为空，拒绝作为有效解析结果")

    stats = _collect_stats(document)
    if stats.element_count == 0:
        raise DocumentParseError("解析结果不包含任何文档元素")

    warnings = list(error_messages)
    if conversion_status == "partial_success":
        warnings.insert(0, "Docling 返回 partial_success：仅部分页面/内容解析成功")
    if (
        document_format == "pdf"
        and pdf_text_layer is not None
        and not pdf_text_layer.has_text_layer
        and effective_options.ocr_mode == "off"
    ):
        warnings.append("PDF 无可用文字层且 OCR 已关闭，结果可能不完整")

    ocr_used = False
    if document_format == "pdf" and effective_options.ocr_mode != "off":
        if effective_options.ocr_mode == "force":
            ocr_used = True
        elif pdf_text_layer is not None:
            ocr_used = (
                not pdf_text_layer.has_text_layer
                or pdf_text_layer.pages_with_text < pdf_text_layer.page_count
            )

    pages = list(getattr(document, "pages", {}) or {})
    page_count = len(pages) if pages else None
    duration_ms = (time.perf_counter() - started) * 1000
    return ParsedDocument(
        source=SourceMetadata(
            filename=path.name,
            source_path=_display_source_path(path),
            format=document_format,
            title=_extract_title(document, path.stem),
            page_count=page_count,
            sheet_names=_extract_sheet_names(document),
            pdf_text_layer=(
                {
                    "page_count": pdf_text_layer.page_count,
                    "text_chars": pdf_text_layer.text_chars,
                    "pages_with_text": pdf_text_layer.pages_with_text,
                    "has_text_layer": pdf_text_layer.has_text_layer,
                }
                if pdf_text_layer is not None
                else None
            ),
            docling_origin=_origin_metadata(document, path),
        ),
        status=(
            ParseStatus.PARTIAL
            if conversion_status == "partial_success"
            else ParseStatus.SUCCESS
        ),
        markdown=markdown,
        docling_document=document,
        stats=stats,
        duration_ms=duration_ms,
        ocr_used=ocr_used,
        warnings=warnings,
    )


def export_parsed_document(
    result: ParsedDocument,
    output_dir: Path | str,
) -> ExportedArtifacts:
    """导出 ``<stem>.md``、``<stem>.json`` 与来源/统计 ``<stem>.meta.json``。"""

    if result.status == ParseStatus.FAILED:
        raise DocumentParseError("解析失败的结果不允许导出为成功产物")

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = Path(result.source.filename).stem
    markdown_path = directory / f"{stem}.md"
    json_path = directory / f"{stem}.json"
    metadata_path = directory / f"{stem}.meta.json"

    markdown_text = result.markdown
    if not markdown_text.endswith("\n"):
        markdown_text += "\n"
    markdown_path.write_text(markdown_text, encoding="utf-8")

    if result.docling_document is not None:
        modules = _load_docling_modules()
        result.docling_document.save_as_json(
            json_path,
            image_mode=modules.ImageRefMode.PLACEHOLDER,
            ensure_ascii=False,
        )
    else:
        payload = {
            "format": result.source.format,
            "source": asdict(result.source),
            "document_metadata": result.document_metadata,
            "markdown_file": markdown_path.name,
        }
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    metadata_payload = {
        "source": asdict(result.source),
        "status": result.status.value,
        "duration_ms": round(result.duration_ms, 2),
        "ocr_used": result.ocr_used,
        "warnings": result.warnings,
        "stats": asdict(result.stats),
        "document_metadata": result.document_metadata,
        "artifacts": {
            "markdown": markdown_path.name,
            "json": json_path.name,
        },
    }
    metadata_path.write_text(
        json.dumps(metadata_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return ExportedArtifacts(
        markdown_path=markdown_path,
        json_path=json_path,
        metadata_path=metadata_path,
    )


def load_docling_document(json_path: Path | str) -> Any:
    """从已保存 JSON 重新加载 DoclingDocument，不重新运行解析模型。"""

    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"JSON 文件不存在：{path}")
    modules = _load_docling_modules()
    try:
        return modules.DoclingDocument.load_from_json(path)
    except Exception as exc:
        raise DocumentParseError(f"无法加载 DoclingDocument JSON：{exc}") from exc


def _provenance_list(item: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for provenance in getattr(item, "prov", []) or []:
        bbox = getattr(provenance, "bbox", None)
        bbox_payload: dict[str, Any] | None = None
        if bbox is not None:
            bbox_payload = {
                "l": bbox.l,
                "t": bbox.t,
                "r": bbox.r,
                "b": bbox.b,
                "coord_origin": _enum_value(
                    getattr(bbox, "coord_origin", "")
                ),
            }
        charspan = getattr(provenance, "charspan", None)
        result.append(
            {
                "page_no": getattr(provenance, "page_no", None),
                "bbox": bbox_payload,
                "charspan": list(charspan) if charspan is not None else None,
            }
        )
    return result


def _table_rows(table: Any) -> list[list[str]]:
    data = getattr(table, "data", None)
    if data is None:
        return []
    grid = getattr(data, "grid", []) or []
    return [[str(getattr(cell, "text", "")) for cell in row] for row in grid]


def _item_payload(item: Any) -> dict[str, Any]:
    return {
        "self_ref": str(getattr(item, "self_ref", "") or ""),
        "type": type(item).__name__,
        "label": _enum_value(getattr(item, "label", "")),
        "text": getattr(item, "text", None),
        "provenance": _provenance_list(item),
    }


def inspect_docling_document(document: Any) -> dict[str, Any]:
    """读取原生 DoclingDocument 的元素、表格、页码与 Provenance。"""

    pages = list(getattr(document, "pages", {}).values())
    page_payload = [
        {
            "page_no": getattr(page, "page_no", None),
            "width": getattr(getattr(page, "size", None), "width", None),
            "height": getattr(getattr(page, "size", None), "height", None),
        }
        for page in pages
    ]
    texts = [_item_payload(item) for item in getattr(document, "texts", []) or []]
    pictures = [
        _item_payload(item) for item in getattr(document, "pictures", []) or []
    ]
    groups = [
        {
            "self_ref": str(getattr(group, "self_ref", "") or ""),
            "type": type(group).__name__,
            "label": _enum_value(getattr(group, "label", "")),
            "name": getattr(group, "name", None),
        }
        for group in getattr(document, "groups", []) or []
    ]
    tables: list[dict[str, Any]] = []
    for index, table in enumerate(getattr(document, "tables", []) or []):
        data = getattr(table, "data", None)
        rows = _table_rows(table)
        try:
            markdown = table.export_to_markdown(document)
        except Exception:  # noqa: BLE001 - 检查工具保留已提取行列
            markdown = ""
        tables.append(
            {
                "index": index,
                "self_ref": str(getattr(table, "self_ref", "") or ""),
                "label": _enum_value(getattr(table, "label", "")),
                "num_rows": getattr(data, "num_rows", len(rows)),
                "num_cols": getattr(data, "num_cols", 0),
                "rows": rows,
                "markdown": markdown,
                "provenance": _provenance_list(table),
            }
        )
    origin = getattr(document, "origin", None)
    return {
        "name": getattr(document, "name", None),
        "origin": (
            {
                "filename": getattr(origin, "filename", None),
                "mimetype": getattr(origin, "mimetype", None),
                "binary_hash": getattr(origin, "binary_hash", None),
            }
            if origin is not None
            else None
        ),
        "sheet_names": _extract_sheet_names(document),
        "stats": asdict(_collect_stats(document)),
        "pages": page_payload,
        "texts": texts,
        "tables": tables,
        "pictures": pictures,
        "groups": groups,
    }
