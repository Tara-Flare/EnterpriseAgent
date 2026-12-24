"""F1.1 多格式知识库统一构建脚本与核心逻辑离线测试。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from enterpriseagent.rag.ingestion import multiformat_builder as builder
from enterpriseagent.rag.ingestion.docling_parser import ExportedArtifacts
from enterpriseagent.rag.ingestion.multiformat_builder import (
    DEFAULT_BUILD_COLLECTION_NAME,
    FORMAT_DIRS,
    MULTIFORMAT_SOURCE_FILES,
    MultiFormatBuildError,
    build_multiformat_chunks,
    build_multiformat_index,
    parse_multiformat_sources,
    validate_index_collection_name,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "build_multiformat_kb.py"


def load_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "build_multiformat_kb_test",
        SCRIPT_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tracked_six_sources_exist_and_exclude_scanned_pdf() -> None:
    assert len(MULTIFORMAT_SOURCE_FILES) == 6
    assert all(not path.endswith("_scanned.pdf") for path in MULTIFORMAT_SOURCE_FILES)
    assert {builder._source_format(item) for item in MULTIFORMAT_SOURCE_FILES} == {
        "pdf",
        "docx",
        "xlsx",
    }
    for relative in MULTIFORMAT_SOURCE_FILES:
        assert (PROJECT_ROOT / relative).is_file(), relative
    manifest = json.loads(
        (PROJECT_ROOT / "data/document_samples/metadata_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    manifest_paths = {item["source_path"] for item in manifest["documents"]}
    assert set(MULTIFORMAT_SOURCE_FILES).issubset(manifest_paths)


def test_parse_stage_uses_isolated_work_dir_and_is_repeatable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, Any]] = []

    def fake_parse(source: Path, options: Any) -> Any:
        fmt = source.suffix.lstrip(".").lower()
        calls.append((source.name, options))
        return SimpleNamespace(
            source=SimpleNamespace(format=fmt, filename=source.name),
            status=SimpleNamespace(value="success"),
            warnings=["warning-x"],
        )

    def fake_export(parsed: Any, directory: Path) -> ExportedArtifacts:
        directory.mkdir(parents=True, exist_ok=True)
        stem = Path(parsed.source.filename).stem
        json_path = directory / f"{stem}.json"
        meta_path = directory / f"{stem}.meta.json"
        md_path = directory / f"{stem}.md"
        json_path.write_text("{}", encoding="utf-8")
        meta_path.write_text("{}", encoding="utf-8")
        md_path.write_text("# ok\n", encoding="utf-8")
        return ExportedArtifacts(
            markdown_path=md_path,
            json_path=json_path,
            metadata_path=meta_path,
        )

    monkeypatch.setattr(builder, "parse_document", fake_parse)
    monkeypatch.setattr(builder, "export_parsed_document", fake_export)

    first = parse_multiformat_sources(work_dir=tmp_path)
    second = parse_multiformat_sources(work_dir=tmp_path)
    assert len(first) == 6
    assert len(second) == 6
    assert [item.source_path for item in first] == list(MULTIFORMAT_SOURCE_FILES)
    assert all(item.json_path.is_file() for item in first)
    assert all(
        item.json_path.parent.parent == tmp_path / "parsed"
        for item in first
    )
    assert all(
        item.json_path.parent.name == FORMAT_DIRS[item.format]
        for item in first
    )
    assert len(calls) == 12


def test_chunk_stage_requires_parse_stage_and_is_repeatable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(MultiFormatBuildError, match="请先执行 --stage parse"):
        build_multiformat_chunks(work_dir=tmp_path)

    # 先在隔离目录生成解析占位产物，验证切分阶段只依赖 work_dir
    for relative in MULTIFORMAT_SOURCE_FILES:
        fmt = builder._source_format(relative)
        directory = tmp_path / "parsed" / FORMAT_DIRS[fmt]
        directory.mkdir(parents=True, exist_ok=True)
        stem = Path(relative).stem
        (directory / f"{stem}.json").write_text("{}", encoding="utf-8")
        (directory / f"{stem}.meta.json").write_text("{}", encoding="utf-8")

    chunk_calls: list[Path] = []

    def fake_chunk(
        parsed_json: Path,
        manifest: Path,
        *,
        meta_path: Path,
        config: Any,
        project_root: Path,
    ) -> Any:
        _ = manifest, config, project_root
        assert meta_path.is_file()
        chunk_calls.append(parsed_json)
        return SimpleNamespace(chunks=[object(), object()], warnings=["chunk-warning"])

    def fake_write(result: Any, output: Path) -> tuple[Path, Path]:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("{}\n", encoding="utf-8")
        stats = output.with_suffix(".stats.json")
        stats.write_text("{}", encoding="utf-8")
        return output, stats

    monkeypatch.setattr(builder, "chunk_parsed_document", fake_chunk)
    monkeypatch.setattr(builder, "write_chunks_jsonl", fake_write)

    first = build_multiformat_chunks(work_dir=tmp_path)
    second = build_multiformat_chunks(work_dir=tmp_path)
    assert len(first) == 6
    assert len(second) == 6
    assert all(item.chunk_count == 2 for item in first)
    assert all(item.chunks_path.is_file() for item in first)
    assert all(item.chunks_path.parent.parent == tmp_path / "chunks" for item in first)
    assert len(chunk_calls) == 12


def test_index_stage_guards_protected_collections_and_never_recreates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = SimpleNamespace(
        embedding_dimension=4,
        docling_collection_name="enterprise_chunks_docling_v1",
    )
    with pytest.raises(MultiFormatBuildError, match="拒绝写入现有 Collection"):
        validate_index_collection_name("enterprise_chunks_docling_v1", settings)
    with pytest.raises(MultiFormatBuildError, match="拒绝写入现有 Collection"):
        validate_index_collection_name("enterprise_chunks_markdown_v1", settings)
    with pytest.raises(MultiFormatBuildError, match="不能为空"):
        validate_index_collection_name("   ", settings)
    configured_build = SimpleNamespace(
        embedding_dimension=4,
        docling_collection_name=DEFAULT_BUILD_COLLECTION_NAME,
    )
    assert (
        validate_index_collection_name(
            DEFAULT_BUILD_COLLECTION_NAME,
            configured_build,
        )
        == DEFAULT_BUILD_COLLECTION_NAME
    )
    custom_production = SimpleNamespace(
        embedding_dimension=4,
        docling_collection_name="custom_production_collection",
    )
    with pytest.raises(MultiFormatBuildError, match="拒绝写入现有 Collection"):
        validate_index_collection_name(
            "custom_production_collection",
            custom_production,
        )

    store_created: list[Any] = []

    class FakeStore:
        def __init__(self, received_settings: Any) -> None:
            self.settings = received_settings
            self.closed = False
            store_created.append(self)

        def build_docling(
            self,
            chunks: list[Any],
            embedder: Any,
            *,
            recreate: bool = False,
            batch_size: int | None = None,
        ) -> Any:
            _ = embedder
            assert recreate is False
            assert chunks == ["chunk-a", "chunk-b"]
            assert self.settings.docling_collection_name == (
                DEFAULT_BUILD_COLLECTION_NAME
            )
            return SimpleNamespace(
                collection_name=self.settings.docling_collection_name,
                count=len(chunks),
                reused=False,
                embedding_model="fake-model",
            )

        def close(self) -> None:
            self.closed = True

    class FakeHTTPClient:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: object) -> bool:
            _ = args
            return False

    monkeypatch.setattr(builder, "load_multiformat_chunks", lambda paths: (["chunk-a", "chunk-b"], []))
    monkeypatch.setattr(builder, "httpx", SimpleNamespace(Client=FakeHTTPClient))
    monkeypatch.setattr(
        builder.DashScopeEmbedder,
        "from_settings",
        lambda http, received_settings: "embedder",
    )
    monkeypatch.setattr(builder, "QdrantVectorStore", FakeStore)

    # 缺少 Chunk 输入时明确要求先执行 chunk 阶段（使用真实 load_multiformat_chunks）
    monkeypatch.undo()
    with pytest.raises(MultiFormatBuildError, match="请先执行 --stage chunk"):
        build_multiformat_index(work_dir=tmp_path, settings=settings)

    monkeypatch.setattr(builder, "load_multiformat_chunks", lambda paths: (["chunk-a", "chunk-b"], []))
    monkeypatch.setattr(builder, "httpx", SimpleNamespace(Client=FakeHTTPClient))
    monkeypatch.setattr(
        builder.DashScopeEmbedder,
        "from_settings",
        lambda http, received_settings: "embedder",
    )
    monkeypatch.setattr(builder, "QdrantVectorStore", FakeStore)

    with pytest.raises(MultiFormatBuildError, match="拒绝写入现有 Collection"):
        build_multiformat_index(
            work_dir=tmp_path,
            settings=settings,
            collection_name="enterprise_chunks_docling_v1",
        )
    first = build_multiformat_index(work_dir=tmp_path, settings=settings)
    assert first.collection_name == DEFAULT_BUILD_COLLECTION_NAME
    assert first.chunk_count == 2
    assert first.reused is False
    assert first.dimension == 4
    assert len(first.input_paths) == 6
    assert store_created[-1].closed is True


def test_cli_supports_individual_stages_and_reports_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = load_script()
    calls: list[tuple[str, str]] = []

    monkeypatch.setattr(
        script,
        "parse_multiformat_sources",
        lambda **kwargs: (
            calls.append(("parse", str(kwargs["work_dir"])))
            or [SimpleNamespace(to_dict=lambda: {"stage": "parse"})]
        ),
    )
    monkeypatch.setattr(
        script,
        "build_multiformat_chunks",
        lambda **kwargs: (
            calls.append(("chunk", str(kwargs["work_dir"])))
            or [SimpleNamespace(to_dict=lambda: {"stage": "chunk"})]
        ),
    )
    monkeypatch.setattr(
        script,
        "build_multiformat_index",
        lambda **kwargs: (
            calls.append(("index", str(kwargs["work_dir"])))
            or SimpleNamespace(to_dict=lambda: {"stage": "index"})
        ),
    )
    assert script.main(["--stage", "parse", "--work-dir", str(tmp_path)]) == 0
    assert calls == [("parse", str(tmp_path))]
    output = json.loads(capsys.readouterr().out)
    assert output["stages"]["parse"] == [{"stage": "parse"}]

    assert script.main(["--stage", "index", "--work-dir", str(tmp_path)]) == 0
    assert calls[-1] == ("index", str(tmp_path))

    def failing_parse(**kwargs: Any) -> Any:
        _ = kwargs
        raise MultiFormatBuildError("缺少依赖")

    monkeypatch.setattr(script, "parse_multiformat_sources", failing_parse)
    assert script.main(["--stage", "parse", "--work-dir", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert "多格式知识库构建失败：缺少依赖" in captured.err
