"""检查 P5.2 Docling Chunk JSONL 的正文、Contextualized Text 与来源信息。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from enterpriseagent.schemas.chunk import Chunk


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查 Docling Chunk JSONL")
    parser.add_argument("--input", type=Path, required=True, help="Chunk JSONL 路径")
    parser.add_argument(
        "--index",
        type=int,
        default=None,
        help="显示指定 0-based Chunk 的完整内容",
    )
    parser.add_argument("--json", action="store_true", help="以 JSON 输出")
    return parser.parse_args(argv)


def load_chunks(path: Path) -> list[Chunk]:
    if not path.exists():
        raise FileNotFoundError(f"Chunk JSONL 不存在：{path}")
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                chunks.append(Chunk.model_validate_json(line))
            except Exception as error:
                raise ValueError(f"{path}:{line_number} 校验失败：{error}") from error
    if not chunks:
        raise ValueError(f"Chunk JSONL 为空：{path}")
    return chunks


def _print_summary(chunks: list[Chunk]) -> None:
    token_counts = [chunk.token_count or 0 for chunk in chunks]
    print(f"Chunks: {len(chunks)}")
    print(
        "Tokens: "
        f"min={min(token_counts)} max={max(token_counts)} "
        f"avg={round(sum(token_counts) / len(token_counts), 2)}"
    )
    print(
        "Strategy: "
        + ", ".join(sorted({chunk.strategy.value for chunk in chunks}))
    )
    for chunk in chunks:
        print(
            f"[{chunk.chunk_index}] {chunk.chunk_id} "
            f"tokens={chunk.token_count} raw={chunk.raw_token_count} "
            f"section={chunk.section!r} sheet={_sheet_of(chunk)!r} "
            f"pages={chunk.page_numbers} refs={chunk.source_item_refs}"
        )


def _sheet_of(chunk: Chunk) -> str | None:
    for provenance in chunk.provenance:
        if provenance.sheet_name:
            return provenance.sheet_name
    return None


def _print_chunk(chunk: Chunk) -> None:
    print(f"Chunk index: {chunk.chunk_index}")
    print(f"Chunk ID: {chunk.chunk_id}")
    print(f"Business: {chunk.document_id} v{chunk.version} {chunk.title}")
    print(
        f"Status/Roles: {chunk.status.value} / "
        + ", ".join(role.value for role in chunk.allowed_roles)
    )
    print(f"Source: {chunk.source_path} ({chunk.source_format})")
    print(f"Source File ID: {chunk.source_file_id}")
    print(f"Source Hash: {chunk.source_content_hash} ({chunk.source_content_hash_basis})")
    print(f"Section: {chunk.section} (index={chunk.section_index})")
    print(f"Headings: {chunk.headings}")
    print(f"Captions: {chunk.captions}")
    print(f"Sheet: {_sheet_of(chunk)}")
    print(f"Pages: {chunk.page_numbers}")
    print(f"Source item refs: {chunk.source_item_refs}")
    print(f"Table context refs: {chunk.table_context_refs}")
    print(
        f"Tokenizer: {chunk.tokenizer_name} ({chunk.tokenizer_class}) "
        f"approx={chunk.tokenizer_approximation}"
    )
    print(
        f"Tokens: contextualized={chunk.token_count} raw={chunk.raw_token_count} "
        f"budget={chunk.token_budget}"
    )
    print(f"Location basis: {chunk.location_basis}")
    print("Provenance:")
    for provenance in chunk.provenance:
        print(
            "  "
            f"ref={provenance.item_ref} label={provenance.item_label} "
            f"scope={provenance.provenance_scope} "
            f"page_no={provenance.page_no} sheet={provenance.sheet_name} "
            f"sheet_index={provenance.sheet_index} cell_range={provenance.cell_range} "
            f"bbox={provenance.bbox} bbox_unit={provenance.bbox_unit} "
            f"coord_origin={provenance.coord_origin} charspan={provenance.charspan}"
        )
    print("\n--- Raw Chunk Text ---")
    print(chunk.content)
    print("\n--- Contextualized Text ---")
    print(chunk.contextualized_text or "")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        chunks = load_chunks(args.input)
    except (FileNotFoundError, ValueError) as error:
        print(f"检查失败：{error}")
        return 1
    if args.index is not None:
        if not 0 <= args.index < len(chunks):
            print(f"检查失败：Chunk index 越界（0-{len(chunks) - 1}）")
            return 1
        selected = chunks[args.index]
        if args.json:
            print(
                json.dumps(
                    selected.model_dump(mode="json"),
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            _print_chunk(selected)
        return 0
    if args.json:
        print(
            json.dumps(
                [chunk.model_dump(mode="json") for chunk in chunks],
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        _print_summary(chunks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
