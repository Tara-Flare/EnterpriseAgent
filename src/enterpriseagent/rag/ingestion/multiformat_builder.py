"""多格式知识库统一构建核心：解析、切分与隔离 Collection 入库。

复用既有 P5.1 解析、P5.2 HybridChunking、DashScope Embedding 与 Qdrant
建库模块，支持从仓库跟踪的 6 份原始样例文件分阶段完整重建，不依赖现有
ignored 的 parsed/chunks 产物，也不删除或覆盖现有 Collection。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx

from enterpriseagent.config import Settings, get_settings
from enterpriseagent.rag.ingestion.docling_chunker import (
    DEFAULT_METADATA_MANIFEST,
    DoclingChunkingConfig,
    DoclingChunkingError,
    chunk_parsed_document,
    write_chunks_jsonl,
)
from enterpriseagent.rag.ingestion.docling_parser import (
    DoclingDependencyError,
    DocumentParseError,
    ParseOptions,
    UnsupportedDocumentFormatError,
    detect_document_format,
    export_parsed_document,
    parse_document,
)
from enterpriseagent.rag.retrieval.embedding import DashScopeEmbedder
from enterpriseagent.rag.retrieval.qdrant_index import (
    COLLECTION_NAMES,
    DOCLING_COLLECTION_NAME,
    QdrantVectorStore,
)
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_WORK_DIR = (
    PROJECT_ROOT / "data" / "document_samples" / "generated"
)
DEFAULT_BUILD_COLLECTION_NAME = "enterprise_chunks_docling_build_v1"

# 6 份主验证原始样例；扫描版 PDF 仅作 OCR 对照，不参与主知识库构建。
MULTIFORMAT_SOURCE_FILES: tuple[str, ...] = (
    "data/document_samples/source/FIN-001_travel_policy.pdf",
    "data/document_samples/source/FIN-001_travel_standards.xlsx",
    "data/document_samples/source/HR-003_leave_policy.docx",
    "data/document_samples/source/ADM-005_contract_policy.pdf",
    "data/document_samples/source/FIN-002_reimbursement_policy.docx",
    "data/document_samples/source/HR-001_job_level.xlsx",
)
FORMAT_DIRS: dict[str, str] = {
    "pdf": "pdf_text",
    "docx": "docx",
    "xlsx": "xlsx",
}
PROTECTED_COLLECTIONS: frozenset[str] = frozenset(
    {
        DOCLING_COLLECTION_NAME,
        "enterprise_chunks_fixed_v1",
        "enterprise_chunks_markdown_v1",
        "enterprise_chunks_docling_verify_v1",
    }
)


class MultiFormatBuildError(RuntimeError):
    """多格式知识库构建失败，提供明确阶段与原因。"""


@dataclass(frozen=True)
class ParsedSourceArtifact:
    source_path: str
    format: str
    json_path: Path
    meta_path: Path
    markdown_path: Path
    status: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "format": self.format,
            "json_path": str(self.json_path),
            "meta_path": str(self.meta_path),
            "markdown_path": str(self.markdown_path),
            "status": self.status,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ChunkSourceArtifact:
    source_path: str
    format: str
    chunks_path: Path
    stats_path: Path
    chunk_count: int
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "format": self.format,
            "chunks_path": str(self.chunks_path),
            "stats_path": str(self.stats_path),
            "chunk_count": self.chunk_count,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class MultiFormatIndexResult:
    collection_name: str
    chunk_count: int
    reused: bool
    embedding_model: str
    dimension: int
    input_paths: tuple[Path, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "collection_name": self.collection_name,
            "chunk_count": self.chunk_count,
            "reused": self.reused,
            "embedding_model": self.embedding_model,
            "dimension": self.dimension,
            "input_paths": [str(path) for path in self.input_paths],
        }


def _relative_source_path(project_root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise MultiFormatBuildError(f"原始样例路径非法：{relative}")
    resolved = (project_root / path).resolve()
    if not resolved.is_relative_to(project_root.resolve()):
        raise MultiFormatBuildError(f"原始样例路径超出项目目录：{relative}")
    if not resolved.is_file():
        raise MultiFormatBuildError(
            f"缺少 Git 跟踪的原始样例文件：{relative}；"
            "请确认仓库样例文件完整"
        )
    return resolved


def _source_format(relative: str) -> str:
    try:
        document_format = detect_document_format(Path(relative))
    except UnsupportedDocumentFormatError as error:
        raise MultiFormatBuildError(str(error)) from error
    if document_format not in FORMAT_DIRS:
        raise MultiFormatBuildError(
            f"多格式构建仅支持 PDF/DOCX/XLSX：{relative}"
        )
    return document_format


def _parsed_paths(
    work_dir: Path,
    relative: str,
) -> tuple[Path, Path, Path]:
    document_format = _source_format(relative)
    stem = Path(relative).stem
    directory = work_dir / "parsed" / FORMAT_DIRS[document_format]
    return (
        directory / f"{stem}.json",
        directory / f"{stem}.meta.json",
        directory / f"{stem}.md",
    )


def _chunk_paths(
    work_dir: Path,
    relative: str,
) -> tuple[Path, Path]:
    document_format = _source_format(relative)
    stem = Path(relative).stem
    directory = work_dir / "chunks" / FORMAT_DIRS[document_format]
    return (
        directory / f"{stem}.jsonl",
        directory / f"{stem}.stats.json",
    )


def parse_multiformat_sources(
    *,
    project_root: Path = PROJECT_ROOT,
    work_dir: Path = DEFAULT_WORK_DIR,
    options: ParseOptions | None = None,
) -> list[ParsedSourceArtifact]:
    """解析 6 份仓库原始样例并导出到独立 work_dir/parsed。"""

    artifacts: list[ParsedSourceArtifact] = []
    for relative in MULTIFORMAT_SOURCE_FILES:
        source_path = _relative_source_path(project_root, relative)
        try:
            parsed = parse_document(source_path, options)
            if parsed.source.format not in FORMAT_DIRS:
                raise MultiFormatBuildError(
                    f"解析产物格式不支持：{parsed.source.format}"
                )
            directory = (
                Path(work_dir) / "parsed" / FORMAT_DIRS[parsed.source.format]
            )
            exported = export_parsed_document(parsed, directory)
        except MultiFormatBuildError:
            raise
        except (
            DoclingDependencyError,
            DocumentParseError,
            UnsupportedDocumentFormatError,
            OSError,
            ValueError,
        ) as error:
            raise MultiFormatBuildError(
                f"解析阶段失败（{relative}）：{error}"
            ) from error
        expected_json, expected_meta, expected_md = _parsed_paths(
            Path(work_dir),
            relative,
        )
        if (
            exported.json_path.resolve() != expected_json.resolve()
            or exported.metadata_path.resolve() != expected_meta.resolve()
            or exported.markdown_path.resolve() != expected_md.resolve()
        ):
            raise MultiFormatBuildError(
                f"解析阶段产物命名不符合预期：{relative}"
            )
        artifacts.append(
            ParsedSourceArtifact(
                source_path=relative,
                format=parsed.source.format,
                json_path=exported.json_path,
                meta_path=exported.metadata_path,
                markdown_path=exported.markdown_path,
                status=str(getattr(parsed.status, "value", parsed.status)),
                warnings=tuple(parsed.warnings),
            )
        )
    return artifacts


def build_multiformat_chunks(
    *,
    project_root: Path = PROJECT_ROOT,
    work_dir: Path = DEFAULT_WORK_DIR,
    manifest_path: Path | str | None = None,
    config: DoclingChunkingConfig | None = None,
) -> list[ChunkSourceArtifact]:
    """从 work_dir/parsed 切分 6 份样例到 work_dir/chunks；不依赖旧产物。"""

    work = Path(work_dir)
    manifest = (
        Path(manifest_path)
        if manifest_path is not None
        else Path(project_root) / "data" / "document_samples" / "metadata_manifest.json"
    )
    if manifest_path is None and not manifest.is_file():
        manifest = DEFAULT_METADATA_MANIFEST
    if not manifest.is_file():
        raise MultiFormatBuildError(f"元数据 Manifest 不存在：{manifest}")
    effective_config = config or DoclingChunkingConfig()
    artifacts: list[ChunkSourceArtifact] = []
    for relative in MULTIFORMAT_SOURCE_FILES:
        _relative_source_path(project_root, relative)
        expected_json, expected_meta, _ = _parsed_paths(work, relative)
        missing = [
            path
            for path in (expected_json, expected_meta)
            if not path.is_file()
        ]
        if missing:
            raise MultiFormatBuildError(
                f"切分阶段缺少解析产物（{relative}）：{missing[0]}；"
                "请先执行 --stage parse"
            )
        try:
            result = chunk_parsed_document(
                expected_json,
                manifest,
                meta_path=expected_meta,
                config=effective_config,
                project_root=project_root,
            )
            expected_chunks, expected_stats = _chunk_paths(work, relative)
            chunks_path, stats_path = write_chunks_jsonl(
                result,
                expected_chunks,
            )
        except MultiFormatBuildError:
            raise
        except (
            DoclingDependencyError,
            DoclingChunkingError,
            OSError,
            ValueError,
        ) as error:
            raise MultiFormatBuildError(
                f"切分阶段失败（{relative}）：{error}"
            ) from error
        if (
            chunks_path.resolve() != expected_chunks.resolve()
            or stats_path.resolve() != expected_stats.resolve()
        ):
            raise MultiFormatBuildError(
                f"切分阶段产物命名不符合预期：{relative}"
            )
        artifacts.append(
            ChunkSourceArtifact(
                source_path=relative,
                format=_source_format(relative),
                chunks_path=chunks_path,
                stats_path=stats_path,
                chunk_count=len(result.chunks),
                warnings=tuple(result.warnings),
            )
        )
    return artifacts


def load_multiformat_chunks(
    paths: Sequence[Path],
) -> tuple[list[Chunk], list[tuple[Path, int]]]:
    """加载并校验全部 Docling Chunk JSONL，检查策略与跨文件 ID 唯一性。"""

    if not paths:
        raise MultiFormatBuildError("至少需要一个 Docling Chunk 输入文件")
    all_chunks: list[Chunk] = []
    counts: list[tuple[Path, int]] = []
    seen_ids: dict[str, Path] = {}
    for path in paths:
        if not path.is_file():
            raise MultiFormatBuildError(
                f"缺少 Chunk 产物：{path}；请先执行 --stage chunk"
            )
        file_chunks: list[Chunk] = []
        try:
            with path.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue
                    try:
                        chunk = Chunk.model_validate_json(line)
                    except Exception as error:
                        raise MultiFormatBuildError(
                            f"{path}:{line_number} Chunk 校验失败：{error}"
                        ) from error
                    if chunk.strategy != ChunkStrategy.DOCLING_HYBRID:
                        raise MultiFormatBuildError(
                            f"{path}:{line_number} 仅支持 "
                            f"{ChunkStrategy.DOCLING_HYBRID.value} Chunk"
                        )
                    file_chunks.append(chunk)
        except OSError as error:
            raise MultiFormatBuildError(f"无法读取 Chunk 文件 {path}：{error}") from error
        if not file_chunks:
            raise MultiFormatBuildError(f"Chunk 文件为空：{path}")
        counts.append((path, len(file_chunks)))
        for chunk in file_chunks:
            previous = seen_ids.get(chunk.chunk_id)
            if previous is not None:
                raise MultiFormatBuildError(
                    f"Chunk ID 重复：{chunk.chunk_id}（{previous} 与 {path}）"
                )
            seen_ids[chunk.chunk_id] = path
            all_chunks.append(chunk)
    return all_chunks, counts


def validate_index_collection_name(
    collection_name: str,
    settings: Settings | Any | None = None,
) -> str:
    """校验构建目标 Collection：禁止写入现有生产/验证 Collection。"""

    normalized = str(collection_name or "").strip()
    if not normalized:
        raise MultiFormatBuildError("--collection 不能为空")
    protected = set(PROTECTED_COLLECTIONS)
    for name in COLLECTION_NAMES.values():
        protected.add(str(name))
    if settings is not None:
        configured = getattr(settings, "docling_collection_name", None)
        if (
            isinstance(configured, str)
            and configured.strip()
            and configured.strip() != DEFAULT_BUILD_COLLECTION_NAME
        ):
            protected.add(configured.strip())
    if normalized in protected:
        raise MultiFormatBuildError(
            f"拒绝写入现有 Collection：{normalized}；"
            "请使用隔离的 --collection 名称（默认 "
            f"{DEFAULT_BUILD_COLLECTION_NAME}）"
        )
    return normalized


def build_multiformat_index(
    *,
    project_root: Path = PROJECT_ROOT,
    work_dir: Path = DEFAULT_WORK_DIR,
    settings: Settings | Any | None = None,
    collection_name: str = DEFAULT_BUILD_COLLECTION_NAME,
    batch_size: int | None = None,
) -> MultiFormatIndexResult:
    """构建隔离 Docling Collection；不删除、不重建、不覆盖现有 Collection。"""

    active_settings = settings or get_settings()
    collection = validate_index_collection_name(
        collection_name,
        active_settings,
    )
    paths = [
        _chunk_paths(Path(work_dir), relative)[0]
        for relative in MULTIFORMAT_SOURCE_FILES
    ]
    chunks, _ = load_multiformat_chunks(paths)
    if hasattr(active_settings, "model_copy"):
        updated_settings = active_settings.model_copy(
            update={"docling_collection_name": collection}
        )
    else:
        payload = dict(vars(active_settings))
        payload["docling_collection_name"] = collection
        updated_settings = SimpleNamespace(**payload)
    try:
        with httpx.Client() as http_client:
            embedder = DashScopeEmbedder.from_settings(
                http_client,
                updated_settings,
            )
            store = QdrantVectorStore(updated_settings)
            try:
                result = store.build_docling(
                    chunks,
                    embedder,
                    recreate=False,
                    batch_size=batch_size,
                )
            finally:
                close = getattr(store, "close", None)
                if callable(close):
                    close()
    except MultiFormatBuildError:
        raise
    except Exception as error:
        raise MultiFormatBuildError(f"索引阶段失败：{error}") from error
    dimension = int(
        getattr(updated_settings, "embedding_dimension", 0) or 0
    )
    return MultiFormatIndexResult(
        collection_name=str(result.collection_name),
        chunk_count=int(result.count),
        reused=bool(result.reused),
        embedding_model=str(result.embedding_model),
        dimension=dimension,
        input_paths=tuple(paths),
    )
