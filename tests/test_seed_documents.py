"""企业基础文档生成测试。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import yaml

from enterpriseagent.data_generation.seed import (
    SeedGenerationError,
    generate_seed_documents,
)
from enterpriseagent.schemas.company import CompanyConfig, load_company_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"

OUTPUT_PATHS = {
    "HR-001": Path("hr") / "HR-001_v1.0.md",
    "ADM-001": Path("admin") / "ADM-001_v1.0.md",
    "FIN-001": Path("finance") / "FIN-001_v2.0.md",
}


def load_raw_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    assert isinstance(data, dict)
    return data


def write_config(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "company.yaml"
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def read_document(path: Path) -> tuple[dict[str, Any], str]:
    text = path.read_text(encoding="utf-8")
    parts = text.split("---\n", 2)
    assert len(parts) == 3
    metadata = yaml.safe_load(parts[1])
    assert isinstance(metadata, dict)
    return metadata, parts[2]


def level_range(levels: list[str]) -> str:
    ordered = sorted(levels, key=lambda level: int(level[1:]))
    return f"{ordered[0]}-{ordered[-1]}"


def group_for_level(config: CompanyConfig, level: str) -> int:
    for index, group in enumerate(config.job_level_groups):
        if level in group.levels:
            return index
    raise AssertionError(f"未找到职级 {level} 对应的职级组")


def parse_city_row(path: Path, city: str) -> list[int]:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(f"| {city} |"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            return [int(cell) for cell in cells[1:]]
    raise AssertionError(f"未找到城市 {city} 的住宿标准行")


def test_generate_three_documents(tmp_path: Path) -> None:
    summary = generate_seed_documents(CONFIG_PATH, tmp_path)

    assert summary.counts == {
        "generated": 3,
        "skipped": 0,
        "conflicts": 0,
        "failed": 0,
    }
    for relative_path in OUTPUT_PATHS.values():
        assert (tmp_path / relative_path).is_file()


def test_document_metadata_is_correct(tmp_path: Path) -> None:
    generate_seed_documents(CONFIG_PATH, tmp_path)

    expected_departments = {
        "HR-001": "hr",
        "ADM-001": "admin",
        "FIN-001": "finance",
    }
    expected_versions = {"HR-001": "1.0", "ADM-001": "1.0", "FIN-001": "2.0"}

    for document_id, relative_path in OUTPUT_PATHS.items():
        metadata, _ = read_document(tmp_path / relative_path)
        assert metadata["document_id"] == document_id
        assert metadata["department"] == expected_departments[document_id]
        assert str(metadata["version"]) == expected_versions[document_id]
        assert metadata["status"] == "active"
        assert metadata["allowed_roles"] == ["employee", "manager", "admin"]
        assert str(metadata["effective_date"]) == "2026-01-01"


def test_accommodation_standards_for_specific_levels(tmp_path: Path) -> None:
    config = load_company_config(CONFIG_PATH)
    generate_seed_documents(CONFIG_PATH, tmp_path)
    finance_path = tmp_path / OUTPUT_PATHS["FIN-001"]

    shanghai = parse_city_row(finance_path, "上海")
    assert shanghai[group_for_level(config, "P5")] == 500

    beijing = parse_city_row(finance_path, "北京")
    assert beijing[group_for_level(config, "P8")] == 800


def test_approval_flows_match_config(tmp_path: Path) -> None:
    config = load_company_config(CONFIG_PATH)
    generate_seed_documents(CONFIG_PATH, tmp_path)
    content = (tmp_path / OUTPUT_PATHS["ADM-001"]).read_text(encoding="utf-8")

    for group in config.job_level_groups:
        flow = " → ".join(config.travel.approval_flows[group.id])
        assert f"| {group.name} | {level_range(group.levels)} | {flow} |" in content


def test_modified_amount_propagates(tmp_path: Path) -> None:
    data = deepcopy(load_raw_config())
    data["travel"]["accommodation_standards"]["上海"]["mid_senior"] = 888
    config_path = write_config(tmp_path, data)
    output_dir = tmp_path / "documents"

    generate_seed_documents(config_path, output_dir)
    config = load_company_config(config_path)
    shanghai = parse_city_row(output_dir / OUTPUT_PATHS["FIN-001"], "上海")

    assert shanghai[group_for_level(config, "P5")] == 888


def test_related_documents_exist(tmp_path: Path) -> None:
    generate_seed_documents(CONFIG_PATH, tmp_path)
    metadata_by_id: dict[str, dict[str, Any]] = {}

    for relative_path in OUTPUT_PATHS.values():
        metadata, _ = read_document(tmp_path / relative_path)
        metadata_by_id[metadata["document_id"]] = metadata

    for metadata in metadata_by_id.values():
        for related in metadata["related_documents"]:
            assert related in metadata_by_id


def test_front_matter_is_valid_yaml(tmp_path: Path) -> None:
    generate_seed_documents(CONFIG_PATH, tmp_path)

    for relative_path in OUTPUT_PATHS.values():
        metadata, body = read_document(tmp_path / relative_path)
        assert metadata["title"]
        assert body.strip()


def test_second_generation_skips_identical_files(tmp_path: Path) -> None:
    generate_seed_documents(CONFIG_PATH, tmp_path)
    summary = generate_seed_documents(CONFIG_PATH, tmp_path)

    assert summary.counts == {
        "generated": 0,
        "skipped": 3,
        "conflicts": 0,
        "failed": 0,
    }


def test_conflict_is_reported_and_not_overwritten(tmp_path: Path) -> None:
    generate_seed_documents(CONFIG_PATH, tmp_path)
    finance_path = tmp_path / OUTPUT_PATHS["FIN-001"]
    changed = finance_path.read_text(encoding="utf-8") + "\n人工修改内容\n"
    finance_path.write_text(changed, encoding="utf-8")

    with pytest.raises(SeedGenerationError) as exc_info:
        generate_seed_documents(CONFIG_PATH, tmp_path)

    assert finance_path in exc_info.value.summary.conflicts
    assert finance_path.read_text(encoding="utf-8") == changed


def test_generation_is_deterministic(tmp_path: Path) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    generate_seed_documents(CONFIG_PATH, first_dir)
    generate_seed_documents(CONFIG_PATH, second_dir)

    for relative_path in OUTPUT_PATHS.values():
        first = (first_dir / relative_path).read_bytes()
        second = (second_dir / relative_path).read_bytes()
        assert first == second
