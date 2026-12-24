"""项目内来源路径规范化工具：避免新产物写入构建机绝对路径。"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
_PROJECT_DATA_DIRS = frozenset({"documents", "document_samples", "processed"})


def portable_source_path(value: Path | str) -> str:
    """将项目内来源路径规范化为项目相对 POSIX 路径。

    - 相对路径直接返回 POSIX 形式；
    - 位于当前项目根目录下的绝对路径转为相对路径；
    - 已迁移仓库中的历史绝对路径（包含 data/documents 等目录段）提取相对片段；
    - 项目外路径仅保留文件名，避免泄露构建机目录结构。
    """

    raw = str(value).replace("\\", "/").strip()
    if not raw:
        return raw
    path = Path(raw)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        pass
    parts = path.parts
    for index in range(len(parts) - 2):
        if (
            parts[index] == "data"
            and parts[index + 1] in _PROJECT_DATA_DIRS
        ):
            return Path(*parts[index:]).as_posix()
    return path.name
