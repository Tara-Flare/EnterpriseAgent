"""生成 P5.1 多格式企业文档样例（PDF/DOCX/XLSX/扫描版 PDF）。

样例内容优先复用 ``data/documents`` 中已审核的正式制度，不修改原始 Markdown。
生成逻辑按需导入 reportlab/python-docx/openpyxl/pypdfium2/Pillow。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from enterpriseagent.data_generation.quality import load_document_file
from enterpriseagent.rag.ingestion.docling_parser import probe_pdf_text_layer

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "data" / "document_samples" / "source"
DEFAULT_FONT_CANDIDATES = (
    Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
)
DEFAULT_SYMBOL_FONT_CANDIDATES = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
)
SAMPLE_NOTICE = "本样例为 EnterpriseAgent P5.1 模拟企业文档，内容来源为现有虚拟企业制度。"


@dataclass
class MarkdownBlock:
    kind: Literal["heading", "paragraph", "bullets", "table"]
    level: int = 0
    text: str = ""
    items: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)


@dataclass(frozen=True)
class SamplePaths:
    pdf: Path
    docx: Path
    xlsx: Path
    scanned_pdf: Path
    readme: Path
    contract_pdf: Path
    reimbursement_docx: Path
    job_level_xlsx: Path


def find_cjk_font(font_path: Path | None = None) -> Path:
    """查找可渲染中文的系统字体；不下载或提交字体文件。"""

    if font_path is not None:
        if not font_path.is_file():
            raise FileNotFoundError(f"字体文件不存在：{font_path}")
        return font_path
    for candidate in DEFAULT_FONT_CANDIDATES:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "未找到可用的中文字体，请通过 --font 指定 TTF/TTC 字体文件"
    )


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip().strip("|")
    return [cell.strip() for cell in stripped.split("|")]


def parse_markdown_blocks(body: str) -> list[MarkdownBlock]:
    """将样例 Markdown 正文解析为最小块结构（仅用于样例生成）。"""

    lines = body.splitlines()
    blocks: list[MarkdownBlock] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*$", stripped)
        if heading:
            blocks.append(
                MarkdownBlock(
                    kind="heading",
                    level=len(heading.group(1)),
                    text=heading.group(2).strip(),
                )
            )
            index += 1
            continue
        if stripped.startswith("|"):
            rows: list[list[str]] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                cells = _split_table_row(lines[index])
                if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                    rows.append(cells)
                index += 1
            if rows:
                blocks.append(MarkdownBlock(kind="table", rows=rows))
            continue
        if stripped.startswith(("- ", "* ")):
            items: list[str] = []
            while index < len(lines) and lines[index].strip().startswith(
                ("- ", "* ")
            ):
                items.append(lines[index].strip()[2:].strip())
                index += 1
            blocks.append(MarkdownBlock(kind="bullets", items=items))
            continue
        paragraph: list[str] = []
        while index < len(lines):
            current = lines[index].strip()
            if (
                not current
                or current.startswith(("#", "|", "- ", "* "))
            ):
                break
            paragraph.append(current)
            index += 1
        blocks.append(MarkdownBlock(kind="paragraph", text=" ".join(paragraph)))
    return blocks


def _sample_documents() -> tuple[Any, Any]:
    finance = load_document_file(
        PROJECT_ROOT / "data" / "documents" / "finance" / "FIN-001_v2.0.md"
    )
    leave = load_document_file(
        PROJECT_ROOT / "data" / "documents" / "hr" / "HR-003_v1.0.md"
    )
    return finance, leave


def _verification_documents() -> tuple[Any, Any, Any]:
    contract = load_document_file(
        PROJECT_ROOT / "data" / "documents" / "admin" / "ADM-005_v1.0.md"
    )
    reimbursement = load_document_file(
        PROJECT_ROOT / "data" / "documents" / "finance" / "FIN-002_v1.0.md"
    )
    job_level = load_document_file(
        PROJECT_ROOT / "data" / "documents" / "hr" / "HR-001_v1.0.md"
    )
    return contract, reimbursement, job_level


def _register_reportlab_font(font_path: Path) -> str:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    name = "EnterpriseSampleCJK"
    if name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(name, str(font_path)))
    return name


def _register_symbol_font() -> str | None:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    for candidate in DEFAULT_SYMBOL_FONT_CANDIDATES:
        if not candidate.is_file():
            continue
        name = "EnterpriseSampleSymbol"
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, str(candidate)))
        return name
    return None


def _mixed_markup(
    text: str,
    cjk_font: str,
    symbol_font: str | None,
) -> str:
    """DroidSansFallback 仅覆盖 CJK，ASCII 与箭头分别回退到拉丁/符号字体。"""

    from xml.sax.saxutils import escape

    pieces = re.split(r"([ -~]+|→)", text)
    rendered: list[str] = []
    for piece in pieces:
        if not piece:
            continue
        if re.fullmatch(r"[ -~]+", piece):
            rendered.append(
                f'<font name="Helvetica">{escape(piece)}</font>'
            )
        elif piece == "→":
            if symbol_font is not None:
                rendered.append(
                    f'<font name="{symbol_font}">{escape(piece)}</font>'
                )
            else:
                rendered.append("->")
        else:
            rendered.append(
                f'<font name="{cjk_font}">{escape(piece)}</font>'
            )
    return "".join(rendered)


def _reportlab_styles(font_name: str) -> dict[str, Any]:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.styles import ParagraphStyle

    return {
        "title": ParagraphStyle(
            "SampleTitle",
            fontName=font_name,
            fontSize=22,
            leading=30,
            spaceAfter=16,
            alignment=TA_LEFT,
            textColor=colors.HexColor("#1f2937"),
        ),
        "h1": ParagraphStyle(
            "SampleH1",
            fontName=font_name,
            fontSize=15,
            leading=22,
            spaceBefore=10,
            spaceAfter=6,
            textColor=colors.HexColor("#111827"),
        ),
        "h2": ParagraphStyle(
            "SampleH2",
            fontName=font_name,
            fontSize=13,
            leading=20,
            spaceBefore=10,
            spaceAfter=4,
            textColor=colors.HexColor("#1f2937"),
        ),
        "body": ParagraphStyle(
            "SampleBody",
            fontName=font_name,
            fontSize=10.5,
            leading=18,
            spaceAfter=5,
            firstLineIndent=0,
        ),
        "bullet": ParagraphStyle(
            "SampleBullet",
            fontName=font_name,
            fontSize=10.5,
            leading=18,
            leftIndent=16,
            bulletIndent=4,
            bulletFontName="Helvetica",
            spaceAfter=2,
        ),
        "cell": ParagraphStyle(
            "SampleCell",
            fontName=font_name,
            fontSize=9.5,
            leading=14,
        ),
        "cell_header": ParagraphStyle(
            "SampleCellHeader",
            fontName=font_name,
            fontSize=9.5,
            leading=14,
            textColor=colors.HexColor("#111827"),
        ),
    }


def _reportlab_table(
    rows: list[list[str]],
    styles: dict[str, Any],
    available_width: float,
    cjk_font: str,
    symbol_font: str | None,
) -> Any:
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Table, TableStyle

    column_count = max(len(row) for row in rows)
    normalized = [
        row + [""] * (column_count - len(row))
        for row in rows
    ]
    data = [
        [
            Paragraph(
                _mixed_markup(cell, cjk_font, symbol_font),
                styles["cell_header"] if row_index == 0 else styles["cell"],
            )
            for cell in row
        ]
        for row_index, row in enumerate(normalized)
    ]
    column_width = available_width / column_count
    table = Table(
        data,
        colWidths=[column_width] * column_count,
        repeatRows=1,
        hAlign="LEFT",
    )
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9ca3af")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _render_pdf(
    body: str,
    output_path: Path,
    font_path: Path,
    *,
    page_break_before: str | None = None,
) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
    )

    font_name = _register_reportlab_font(font_path)
    symbol_font = _register_symbol_font()
    styles = _reportlab_styles(font_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title="模拟企业文档样例",
        author="EnterpriseAgent",
        subject="P5.1 多格式文档解析样例",
    )
    story: list[Any] = []
    blocks = parse_markdown_blocks(body)
    inserted_break = False
    for block in blocks:
        if block.kind == "heading":
            if (
                page_break_before
                and not inserted_break
                and page_break_before in block.text
            ):
                story.append(PageBreak())
                inserted_break = True
            style = styles["title"] if block.level == 1 else (
                styles["h1"] if block.level == 2 else styles["h2"]
            )
            story.append(
                Paragraph(
                    _mixed_markup(block.text, font_name, symbol_font),
                    style,
                )
            )
        elif block.kind == "paragraph":
            story.append(
                Paragraph(
                    _mixed_markup(block.text, font_name, symbol_font),
                    styles["body"],
                )
            )
        elif block.kind == "bullets":
            for item in block.items:
                story.append(
                    Paragraph(
                        _mixed_markup(item, font_name, symbol_font),
                        styles["bullet"],
                        bulletText="•",
                    )
                )
            story.append(Spacer(1, 4))
        elif block.kind == "table":
            story.append(
                _reportlab_table(
                    block.rows,
                    styles,
                    A4[0] - 4 * cm,
                    font_name,
                    symbol_font,
                )
            )
            story.append(Spacer(1, 8))
    document.build(story)


def _set_docx_font(style: Any, font_name: str) -> None:
    from docx.oxml.ns import qn

    style.font.name = font_name
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        from docx.oxml import OxmlElement

        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), font_name)


def _render_docx(
    body: str,
    output_path: Path,
    title: str,
    *,
    table_sections: set[str] | None = None,
) -> None:
    from docx import Document
    from docx.shared import Pt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = Document()
    normal = document.styles["Normal"]
    _set_docx_font(normal, "Microsoft YaHei")
    normal.font.size = Pt(10.5)
    document.core_properties.title = title
    document.core_properties.author = "EnterpriseAgent"
    document.core_properties.comments = SAMPLE_NOTICE

    current_heading = ""
    table_sections = table_sections or set()
    for block in parse_markdown_blocks(body):
        if block.kind == "heading":
            current_heading = block.text
            document.add_heading(block.text, level=1 if block.level == 1 else 2)
        elif block.kind == "paragraph":
            document.add_paragraph(block.text)
        elif block.kind == "bullets":
            if current_heading in table_sections:
                rows = []
                for item in block.items:
                    if "：" in item:
                        key, value = item.split("：", 1)
                        rows.append([key.strip(), value.strip()])
                    else:
                        rows.append([item, ""])
                table = document.add_table(
                    rows=len(rows) + 1,
                    cols=2,
                    style="Table Grid",
                )
                table.cell(0, 0).text = "项目"
                table.cell(0, 1).text = "规定"
                for row_index, row in enumerate(rows, start=1):
                    table.cell(row_index, 0).text = row[0]
                    table.cell(row_index, 1).text = row[1]
            else:
                for item in block.items:
                    document.add_paragraph(item, style="List Bullet")
        elif block.kind == "table":
            column_count = max(len(row) for row in block.rows)
            table = document.add_table(
                rows=len(block.rows),
                cols=column_count,
                style="Table Grid",
            )
            for row_index, row in enumerate(block.rows):
                for col_index in range(column_count):
                    table.cell(row_index, col_index).text = (
                        row[col_index] if col_index < len(row) else ""
                    )
    document.save(str(output_path))


def _render_xlsx(output_path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    standards = workbook.active
    standards.title = "住宿标准"
    standards.append(
        [
            "城市",
            "初级员工（P1-P3）",
            "中高级员工（P4-P6）",
            "专家级员工（P7-P8）",
            "单位",
        ]
    )
    standards_rows = [
        ["北京", 400, 550, 800, "CNY 元/晚"],
        ["上海", 400, 500, 800, "CNY 元/晚"],
        ["深圳", 350, 500, 750, "CNY 元/晚"],
        ["杭州", 300, 450, 650, "CNY 元/晚"],
    ]
    for row in standards_rows:
        standards.append(row)

    approval = workbook.create_sheet("出差审批")
    approval.append(["职级组", "审批节点"])
    approval_rows = [
        ["初级员工", "直属主管 → 部门负责人"],
        ["中高级员工", "直属主管 → 部门负责人"],
        ["专家级员工", "部门负责人 → 总经理"],
    ]
    for row in approval_rows:
        approval.append(row)

    notes = workbook.create_sheet("说明")
    notes.append(
        [
            (
                "本工作簿为 EnterpriseAgent P5.1 模拟企业文档样例；"
                "数据来源：FIN-001《差旅费用管理制度》v2.0。"
            )
        ]
    )

    header_fill = PatternFill("solid", fgColor="D9E1F2")
    header_font = Font(bold=True)
    for sheet, widths in (
        (standards, [12, 22, 24, 24, 14]),
        (approval, [18, 30]),
        (notes, [90]),
    ):
        for cell in sheet[1]:
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for column_index, width in enumerate(widths, start=1):
            sheet.column_dimensions[get_column_letter(column_index)].width = width
        if sheet.title != "说明":
            sheet.freeze_panes = "A2"
    workbook.properties.title = "差旅费用标准（模拟企业文档样例）"
    workbook.properties.creator = "EnterpriseAgent"
    workbook.save(str(output_path))


def _xlsx_sheet_title(text: str, index: int, used: set[str]) -> str:
    cleaned = re.sub(r"[\[\]:*?/\\]", "_", text.strip()) or f"Sheet{index}"
    cleaned = cleaned[:31]
    candidate = cleaned
    suffix = 1
    while candidate in used:
        suffix += 1
        marker = f"_{suffix}"
        candidate = cleaned[: 31 - len(marker)] + marker
    used.add(candidate)
    return candidate


def _style_xlsx_sheet(sheet: Any) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    header_fill = PatternFill("solid", fgColor="D9E1F2")
    header_font = Font(bold=True)
    for cell in sheet[1]:
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
    for row in sheet.iter_rows():
        for cell in row:
            cell.alignment = Alignment(
                horizontal=cell.alignment.horizontal or "left",
                vertical="center",
                wrap_text=True,
            )
    for column_index, column in enumerate(sheet.columns, start=1):
        width = max(
            (len(str(cell.value or "")) for cell in column),
            default=8,
        )
        sheet.column_dimensions[get_column_letter(column_index)].width = min(
            max(width + 2, 12),
            80,
        )


def _write_xlsx_content(
    sheet: Any,
    blocks: list[MarkdownBlock],
) -> None:
    row = 1
    for block in blocks:
        if block.kind == "paragraph":
            sheet.cell(row=row, column=1, value=block.text)
            row += 1
            continue
        if block.kind != "bullets":
            continue
        pairs = [
            item.split("：", 1) if "：" in item else [item, ""]
            for item in block.items
        ]
        has_values = any(value for _, value in pairs)
        if has_values:
            sheet.cell(row=row, column=1, value="项目")
            sheet.cell(row=row, column=2, value="规定")
            row += 1
            for key, value in pairs:
                sheet.cell(row=row, column=1, value=key)
                sheet.cell(row=row, column=2, value=value)
                row += 1
        else:
            sheet.cell(row=row, column=1, value="内容")
            row += 1
            for item in block.items:
                sheet.cell(row=row, column=1, value=item)
                row += 1
    if row == 1:
        sheet.cell(row=1, column=1, value="（无正文内容）")


def _render_markdown_xlsx(
    body: str,
    output_path: Path,
    metadata: Any,
) -> None:
    """按 Markdown 章节生成工作簿，保留表格、列表、正文与可信元数据。"""

    from openpyxl import Workbook

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sections: list[tuple[str, list[MarkdownBlock]]] = []
    current_title: str | None = None
    current_blocks: list[MarkdownBlock] = []
    for block in parse_markdown_blocks(body):
        if block.kind == "heading" and block.level == 1:
            continue
        if block.kind == "heading" and block.level == 2:
            if current_title is not None:
                sections.append((current_title, current_blocks))
            current_title = block.text
            current_blocks = []
            continue
        if current_title is None:
            current_title = str(metadata.title)
        current_blocks.append(block)
    if current_title is not None:
        sections.append((current_title, current_blocks))

    workbook = Workbook()
    workbook.remove(workbook.active)
    used_titles: set[str] = set()
    sheet_index = 0
    for section_title, blocks in sections:
        tables = [block for block in blocks if block.kind == "table"]
        others = [block for block in blocks if block.kind != "table"]
        if tables:
            for table_number, table_block in enumerate(tables, start=1):
                sheet_index += 1
                title_text = (
                    section_title
                    if len(tables) == 1
                    else f"{section_title}_表{table_number}"
                )
                sheet = workbook.create_sheet(
                    _xlsx_sheet_title(title_text, sheet_index, used_titles)
                )
                for row_index, row_values in enumerate(table_block.rows, start=1):
                    for col_index, value in enumerate(row_values, start=1):
                        sheet.cell(
                            row=row_index,
                            column=col_index,
                            value=value,
                        )
                sheet.freeze_panes = "A2"
                _style_xlsx_sheet(sheet)
            if others:
                sheet_index += 1
                sheet = workbook.create_sheet(
                    _xlsx_sheet_title(
                        f"{section_title}_说明",
                        sheet_index,
                        used_titles,
                    )
                )
                _write_xlsx_content(sheet, others)
                _style_xlsx_sheet(sheet)
            continue
        sheet_index += 1
        sheet = workbook.create_sheet(
            _xlsx_sheet_title(section_title, sheet_index, used_titles)
        )
        _write_xlsx_content(sheet, others)
        _style_xlsx_sheet(sheet)

    notes = workbook.create_sheet(
        _xlsx_sheet_title("说明", sheet_index + 1, used_titles)
    )
    notes.append(["项目", "内容"])
    notes.append(["文档编号", str(metadata.document_id)])
    notes.append(["名称", str(metadata.title)])
    notes.append(["部门", str(getattr(metadata.department, "value", metadata.department))])
    notes.append(["类别", str(getattr(metadata.category, "value", metadata.category))])
    notes.append(["版本", str(metadata.version)])
    notes.append(["生效日期", metadata.effective_date.isoformat()])
    notes.append(["状态", str(getattr(metadata.status, "value", metadata.status))])
    notes.append(
        [
            "适用权限",
            "、".join(
                str(getattr(role, "value", role))
                for role in metadata.allowed_roles
            ),
        ]
    )
    notes.append(
        [
            "数据来源",
            f"{metadata.document_id}_v{metadata.version}.md",
        ]
    )
    _style_xlsx_sheet(notes)

    workbook.properties.title = metadata.title
    workbook.properties.creator = "EnterpriseAgent"
    workbook.properties.subject = SAMPLE_NOTICE
    workbook.save(str(output_path))


def _render_scanned_pdf(text_pdf: Path, scanned_pdf: Path, scale: float = 2.5) -> None:
    import pypdfium2
    from PIL import Image

    pdf = pypdfium2.PdfDocument(str(text_pdf))
    images: list[Image.Image] = []
    try:
        for index in range(len(pdf)):
            page = pdf[index]
            try:
                bitmap = page.render(scale=scale)
                try:
                    images.append(bitmap.to_pil().convert("RGB"))
                finally:
                    bitmap.close()
            finally:
                page.close()
    finally:
        pdf.close()
    if not images:
        raise RuntimeError("生成的 PDF 没有页面，无法创建扫描版样例")
    scanned_pdf.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        str(scanned_pdf),
        "PDF",
        save_all=True,
        append_images=images[1:],
        resolution=72.0 * scale,
    )


def generate_document_samples(
    source_dir: Path | str = DEFAULT_SOURCE_DIR,
    *,
    font_path: Path | None = None,
    verification_only: bool = False,
) -> SamplePaths:
    """生成多格式样例；verification_only 仅生成新增的 3 份验证文件。"""

    output = Path(source_dir)
    output.mkdir(parents=True, exist_ok=True)
    finance, leave = _sample_documents()
    contract, reimbursement, job_level = _verification_documents()
    cjk_font = find_cjk_font(font_path)

    pdf_path = output / "FIN-001_travel_policy.pdf"
    docx_path = output / "HR-003_leave_policy.docx"
    xlsx_path = output / "FIN-001_travel_standards.xlsx"
    scanned_path = output / "FIN-001_travel_policy_scanned.pdf"
    contract_pdf_path = output / "ADM-005_contract_policy.pdf"
    reimbursement_docx_path = output / "FIN-002_reimbursement_policy.docx"
    job_level_xlsx_path = output / "HR-001_job_level.xlsx"
    readme_path = output / "README.md"

    if verification_only:
        for existing in (pdf_path, docx_path, xlsx_path, scanned_path):
            if not existing.is_file():
                raise FileNotFoundError(f"缺少可复用的已有样例：{existing}")
    else:
        finance_body = finance.content.lstrip("\n")
        _render_pdf(
            finance_body,
            pdf_path,
            cjk_font,
            page_break_before="三、金额计算规则",
        )
        leave_body = leave.content.lstrip("\n")
        _render_docx(
            leave_body,
            docx_path,
            leave.metadata.title,
            table_sections={"考勤规则"},
        )
        _render_xlsx(xlsx_path)
        _render_scanned_pdf(pdf_path, scanned_path)

    contract_body = contract.content.lstrip("\n")
    _render_pdf(
        contract_body,
        contract_pdf_path,
        cjk_font,
        page_break_before="合同评审",
    )
    reimbursement_body = reimbursement.content.lstrip("\n")
    _render_docx(
        reimbursement_body,
        reimbursement_docx_path,
        reimbursement.metadata.title,
    )
    job_level_body = job_level.content.lstrip("\n")
    _render_markdown_xlsx(
        job_level_body,
        job_level_xlsx_path,
        job_level.metadata,
    )

    text_info = probe_pdf_text_layer(pdf_path)
    scanned_info = probe_pdf_text_layer(scanned_path)
    if not text_info.has_text_layer:
        raise RuntimeError("文本型 PDF 未生成可提取文字层")
    if scanned_info.has_text_layer:
        raise RuntimeError(
            "扫描版 PDF 仍包含可提取文字层，不能用于 OCR 验证"
        )

    readme_path.write_text(
        f"""# 多格式企业文档样例

{SAMPLE_NOTICE}

## 主验证文件（6 份）

- `FIN-001_travel_policy.pdf`：由 `data/documents/finance/FIN-001_v2.0.md` 生成的文本型 PDF，含住宿标准与审批表格。
- `FIN-001_travel_standards.xlsx`：由 FIN-001 住宿标准与审批流程整理的工作簿，含“住宿标准”“出差审批”“说明”三个工作表。
- `HR-003_leave_policy.docx`：由 `data/documents/hr/HR-003_v1.0.md` 生成的 DOCX，含标题层级、段落、列表和考勤规则表格。
- `ADM-005_contract_policy.pdf`：由 `data/documents/admin/ADM-005_v1.0.md` 生成的文本型 PDF，仅允许 manager/admin。
- `FIN-002_reimbursement_policy.docx`：由 `data/documents/finance/FIN-002_v1.0.md` 生成的 DOCX。
- `HR-001_job_level.xlsx`：由 `data/documents/hr/HR-001_v1.0.md` 生成的工作簿，含职级划分表、职级应用及可信元数据说明。

## 可选 OCR 对照

- `FIN-001_travel_policy_scanned.pdf`：将文本型 PDF 逐页栅格化生成的扫描版 PDF，无文字层，用于中文 OCR 验证；不参与 6 份主验证文件。

## 边界

- 样例仅用于多格式文档解析与检索验证，不属于正式知识库，不覆盖原 25 份 Markdown 基线。
- 原始 Markdown 文档未修改；`scripts/build_multiformat_kb.py` 将解析产物输出到 `data/document_samples/generated/parsed/`，Chunk 输出到 `data/document_samples/generated/chunks/`。
- 仅生成新增 3 份文件：
  `python scripts/generate_document_samples.py --verification-only`
- 重新生成全部样例：
  `env -u PYTHONPATH uv run --locked --extra document-processing python scripts/generate_document_samples.py`
""",
        encoding="utf-8",
    )
    return SamplePaths(
        pdf=pdf_path,
        docx=docx_path,
        xlsx=xlsx_path,
        scanned_pdf=scanned_path,
        readme=readme_path,
        contract_pdf=contract_pdf_path,
        reimbursement_docx=reimbursement_docx_path,
        job_level_xlsx=job_level_xlsx_path,
    )
