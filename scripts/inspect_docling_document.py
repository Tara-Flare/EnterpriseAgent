"""重新加载已保存的 DoclingDocument JSON 并检查元素、表格与 Provenance。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from enterpriseagent.rag.ingestion.docling_parser import (
    DoclingDependencyError,
    DocumentParseError,
    inspect_docling_document,
    load_docling_document,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查 DoclingDocument JSON")
    parser.add_argument("--input", type=Path, required=True, help="Docling JSON 路径")
    parser.add_argument(
        "--json",
        action="store_true",
        help="输出完整检查结果 JSON",
    )
    return parser.parse_args(argv)


def _format_provenance(provenance: list[dict[str, Any]]) -> str:
    if not provenance:
        return "无"
    parts: list[str] = []
    for item in provenance:
        page_no = item.get("page_no")
        bbox = item.get("bbox")
        charspan = item.get("charspan")
        bbox_text = ""
        if bbox:
            bbox_text = (
                f" bbox=({bbox.get('l'):.1f},{bbox.get('t'):.1f},"
                f"{bbox.get('r'):.1f},{bbox.get('b'):.1f})"
            )
        parts.append(
            f"page={page_no}{bbox_text} charspan={charspan}"
        )
    return "; ".join(parts)


def _print_human(summary: dict[str, Any]) -> None:
    print(f"Document: {summary.get('name')}")
    origin = summary.get("origin") or {}
    print(
        "Origin: "
        f"filename={origin.get('filename')} mimetype={origin.get('mimetype')} "
        f"binary_hash={origin.get('binary_hash')}"
    )
    stats = summary.get("stats") or {}
    print(
        "Stats: "
        f"elements={stats.get('element_count')} texts={stats.get('text_count')} "
        f"tables={stats.get('table_count')} pictures={stats.get('picture_count')} "
        f"groups={stats.get('group_count')} pages={stats.get('page_count')}"
    )
    if summary.get("sheet_names"):
        print(f"Sheets: {', '.join(summary['sheet_names'])}")
    print("Pages:")
    for page in summary.get("pages") or []:
        print(
            f"  page {page.get('page_no')}: "
            f"{page.get('width')} x {page.get('height')}"
        )
    texts = summary.get("texts") or []
    print(f"Texts ({len(texts)}):")
    for index, item in enumerate(texts):
        print(
            f"  [{index}] {item.get('type')} label={item.get('label')} "
            f"self_ref={item.get('self_ref')} "
            f"prov={_format_provenance(item.get('provenance') or [])}"
        )
        print(f"      {item.get('text')}")
    tables = summary.get("tables") or []
    print(f"Tables ({len(tables)}):")
    for table in tables:
        print(
            f"  Table {table.get('index')}: "
            f"{table.get('num_rows')}x{table.get('num_cols')} "
            f"label={table.get('label')} self_ref={table.get('self_ref')} "
            f"prov={_format_provenance(table.get('provenance') or [])}"
        )
        print("    rows:")
        for row in table.get("rows") or []:
            print(f"      {row}")
        markdown = table.get("markdown")
        if markdown:
            print("    markdown:")
            for line in str(markdown).splitlines():
                print(f"      {line}")
    pictures = summary.get("pictures") or []
    print(f"Pictures ({len(pictures)}):")
    for index, item in enumerate(pictures):
        print(
            f"  [{index}] label={item.get('label')} "
            f"self_ref={item.get('self_ref')} "
            f"prov={_format_provenance(item.get('provenance') or [])}"
        )
    groups = summary.get("groups") or []
    print(f"Groups ({len(groups)}):")
    for group in groups:
        print(
            f"  {group.get('type')} label={group.get('label')} "
            f"name={group.get('name')} self_ref={group.get('self_ref')}"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        document = load_docling_document(args.input)
        summary = inspect_docling_document(document)
    except (
        FileNotFoundError,
        DoclingDependencyError,
        DocumentParseError,
    ) as error:
        print(f"检查失败：{error}")
        return 1
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        _print_human(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
