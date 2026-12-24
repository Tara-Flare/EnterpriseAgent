"""P5.3.2 Docling Chunk 向量入库脚本离线测试（Fake Embedder/Qdrant）。"""

from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import httpx
import pytest

from enterpriseagent.rag.retrieval.qdrant_index import DOCLING_COLLECTION_NAME
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy, SourceProvenance
from enterpriseagent.schemas.company import Role
from enterpriseagent.schemas.document import DocumentStatus

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "build_docling_index.py"


def load_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "build_docling_index_test",
        SCRIPT_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_docling_chunk(
    chunk_id: str,
    content: str,
    *,
    contextualized_text: str | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="FIN-001",
        title="差旅费用管理制度",
        content=content,
        section="二、住宿标准",
        section_index=1,
        version="2.0",
        effective_date=date(2026, 1, 1),
        status=DocumentStatus.ACTIVE,
        allowed_roles=[Role.EMPLOYEE, Role.MANAGER, Role.ADMIN],
        related_documents=["HR-001"],
        source_path="data/document_samples/source/FIN-001_travel_policy.pdf",
        char_start=0,
        char_end=len(content),
        line_start=1,
        line_end=2,
        chunk_index=0,
        strategy=ChunkStrategy.DOCLING_HYBRID,
        chunk_size=512,
        chunk_overlap=0,
        is_oversized=False,
        source_format="pdf",
        source_file_id="pdf:samples/sample.pdf:hash",
        source_content_hash="a" * 64,
        source_content_hash_basis="source_file",
        source_item_refs=["#/tables/0"],
        provenance=[
            SourceProvenance(
                item_ref="#/tables/0",
                item_label="table",
                provenance_scope="table_item",
                page_no=1,
                bbox=[0.0, 0.0, 5.0, 5.0],
                bbox_unit="pdf_points",
            )
        ],
        page_numbers=[1],
        headings=["二、住宿标准"],
        captions=[],
        table_context_refs=[],
        contextualized_text=contextualized_text or f"差旅费用管理制度\n二、住宿标准\n{content}",
        tokenizer_name="fake-tokenizer",
        tokenizer_class="FakeTokenizer",
        tokenizer_approximation=True,
        token_budget=512,
        token_count=len(content),
        raw_token_count=len(content),
        sample_identity="simulated-enterprise-sample",
        location_basis="chunk_local",
    )


def make_markdown_chunk(chunk_id: str, content: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="HR-001",
        title="测试制度",
        content=content,
        section="一、总则",
        section_index=0,
        version="1.0",
        effective_date=date(2026, 1, 1),
        status=DocumentStatus.ACTIVE,
        allowed_roles=[Role.EMPLOYEE],
        related_documents=[],
        source_path="data/documents/hr/HR-001_v1.0.md",
        char_start=0,
        char_end=len(content),
        line_start=1,
        line_end=2,
        chunk_index=0,
        strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
        chunk_size=512,
        chunk_overlap=64,
        is_oversized=False,
    )


def write_jsonl(path: Path, chunks: list[Chunk]) -> None:
    path.write_text(
        "\n".join(
            json.dumps(chunk.model_dump(mode="json"), ensure_ascii=False)
            for chunk in chunks
        )
        + "\n",
        encoding="utf-8",
    )


def patch_fake_runtime(
    monkeypatch: pytest.MonkeyPatch,
    script: Any,
) -> tuple[Any, list[dict[str, Any]]]:
    settings = SimpleNamespace(embedding_dimension=4)
    embedder = object()
    calls: list[dict[str, Any]] = []

    class FakeEmbedder:
        @classmethod
        def from_settings(cls, client: Any, received_settings: Any) -> Any:
            _ = client
            assert received_settings is settings
            return embedder

    class FakeStore:
        def __init__(self, received_settings: Any) -> None:
            assert received_settings is settings

        def build_docling(
            self,
            chunks: list[Chunk],
            received_embedder: Any,
            *,
            recreate: bool = False,
            batch_size: int | None = None,
        ) -> Any:
            calls.append(
                {
                    "chunks": chunks,
                    "embedder": received_embedder,
                    "recreate": recreate,
                    "batch_size": batch_size,
                }
            )
            return SimpleNamespace(
                collection_name=DOCLING_COLLECTION_NAME,
                count=len(chunks),
                reused=False,
                embedding_model="fake-model-v1",
            )

    class FakeHttpClient:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> bool:
            _ = args
            return False

    monkeypatch.setattr(script, "get_settings", lambda: settings)
    monkeypatch.setattr(script, "DashScopeEmbedder", FakeEmbedder)
    monkeypatch.setattr(script, "QdrantVectorStore", FakeStore)
    monkeypatch.setattr(httpx, "Client", lambda: FakeHttpClient())
    return embedder, calls


def test_main_merges_multiple_jsonl_and_calls_build_docling_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = load_script()
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    write_jsonl(
        first,
        [
            make_docling_chunk("chk_0000000000000201", "A 第一份一"),
            make_docling_chunk("chk_0000000000000202", "B 第一份二"),
        ],
    )
    write_jsonl(
        second,
        [make_docling_chunk("chk_0000000000000203", "C 第二份一")],
    )
    embedder, calls = patch_fake_runtime(monkeypatch, script)

    exit_code = script.main(
        [
            "--input",
            str(first),
            "--input",
            str(second),
        ]
    )

    assert exit_code == 0
    assert len(calls) == 1
    assert [chunk.chunk_id for chunk in calls[0]["chunks"]] == [
        "chk_0000000000000201",
        "chk_0000000000000202",
        "chk_0000000000000203",
    ]
    assert calls[0]["embedder"] is embedder
    assert calls[0]["recreate"] is False
    assert calls[0]["batch_size"] is None

    output_lines = [
        json.loads(line)
        for line in capsys.readouterr().out.strip().splitlines()
    ]
    assert output_lines[0] == {"input": str(first), "chunks": 2}
    assert output_lines[1] == {"input": str(second), "chunks": 1}
    assert output_lines[2] == {
        "collection": DOCLING_COLLECTION_NAME,
        "chunks": 3,
        "reused": False,
        "embedding_model": "fake-model-v1",
        "dimension": 4,
    }


def test_main_passes_recreate_and_batch_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = load_script()
    path = tmp_path / "chunks.jsonl"
    write_jsonl(
        path,
        [make_docling_chunk("chk_0000000000000211", "A 制度")],
    )
    _, calls = patch_fake_runtime(monkeypatch, script)

    exit_code = script.main(
        [
            "--input",
            str(path),
            "--recreate",
            "--batch-size",
            "2",
        ]
    )

    assert exit_code == 0
    assert len(calls) == 1
    assert calls[0]["recreate"] is True
    assert calls[0]["batch_size"] == 2


def test_invalid_jsonl_is_rejected(tmp_path: Path) -> None:
    script = load_script()
    path = tmp_path / "invalid.jsonl"
    path.write_text("{not valid json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Chunk 校验失败"):
        script.load_chunks(path)


def test_empty_input_file_is_rejected(tmp_path: Path) -> None:
    script = load_script()
    path = tmp_path / "empty.jsonl"
    path.write_text("\n   \n", encoding="utf-8")

    with pytest.raises(ValueError, match="Chunk 文件为空"):
        script.load_chunks(path)


def test_non_docling_chunk_is_rejected(tmp_path: Path) -> None:
    script = load_script()
    path = tmp_path / "markdown.jsonl"
    write_jsonl(
        path,
        [make_markdown_chunk("chk_0000000000000221", "A 制度")],
    )

    with pytest.raises(ValueError, match="docling_hybrid"):
        script.load_chunks(path)


def test_duplicate_chunk_id_across_files_is_rejected(tmp_path: Path) -> None:
    script = load_script()
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    duplicate = make_docling_chunk("chk_0000000000000231", "A 制度")
    write_jsonl(first, [duplicate])
    write_jsonl(second, [duplicate])

    with pytest.raises(ValueError, match="Chunk ID 重复"):
        script.load_all_chunks([first, second])


def test_parse_args_supports_multiple_inputs(tmp_path: Path) -> None:
    script = load_script()
    args = script.parse_args(
        [
            "--input",
            str(tmp_path / "a.jsonl"),
            "--input",
            str(tmp_path / "b.jsonl"),
            "--recreate",
            "--collection",
            "enterprise_chunks_docling_verify_v1",
            "--batch-size",
            "4",
        ]
    )
    assert args.input == [
        tmp_path / "a.jsonl",
        tmp_path / "b.jsonl",
    ]
    assert args.recreate is True
    assert args.collection == "enterprise_chunks_docling_verify_v1"
    assert args.batch_size == 4
