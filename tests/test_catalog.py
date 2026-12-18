"""文档目录模型测试。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from enterpriseagent.schemas.catalog import DocumentCatalog, load_document_catalog

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = PROJECT_ROOT / "configs" / "document_catalog.yaml"


def load_raw_catalog() -> dict[str, Any]:
    with CATALOG_PATH.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    assert isinstance(data, dict)
    return data


def write_catalog(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "document_catalog.yaml"
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def test_load_catalog() -> None:
    catalog = load_document_catalog(CATALOG_PATH)

    assert isinstance(catalog, DocumentCatalog)
    assert len(catalog.documents) == 25
    for department in ("hr", "finance", "admin", "it", "product"):
        count = sum(1 for item in catalog.documents if item.department.value == department)
        assert count == 5
    assert {item.document_id for item in catalog.documents if item.seed} == {
        "HR-001",
        "ADM-001",
        "FIN-001",
    }


def test_wrong_document_count_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_catalog())
    data["documents"].pop()

    with pytest.raises(ValidationError):
        load_document_catalog(write_catalog(tmp_path, data))


def test_duplicate_document_id_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_catalog())
    data["documents"][1]["document_id"] = data["documents"][0]["document_id"]

    with pytest.raises(ValidationError, match="文档编号不能重复"):
        load_document_catalog(write_catalog(tmp_path, data))


def test_department_prefix_mismatch_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_catalog())
    data["documents"][1]["document_id"] = "XX-002"

    with pytest.raises(ValidationError, match="编号前缀"):
        load_document_catalog(write_catalog(tmp_path, data))


def test_missing_related_document_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_catalog())
    data["documents"][1]["related_documents"] = ["HR-999"]

    with pytest.raises(ValidationError, match="不存在的文档"):
        load_document_catalog(write_catalog(tmp_path, data))


def test_self_relation_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_catalog())
    document = data["documents"][1]
    document["related_documents"] = [document["document_id"]]

    with pytest.raises(ValidationError, match="不能关联自身"):
        load_document_catalog(write_catalog(tmp_path, data))


def test_seed_configuration_mismatch_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_catalog())
    data["documents"][1]["seed"] = True

    with pytest.raises(ValidationError, match="种子文档"):
        load_document_catalog(write_catalog(tmp_path, data))


def test_invalid_fact_ref_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_catalog())
    data["documents"][1]["fact_refs"] = ["not a valid ref"]

    with pytest.raises(ValidationError):
        load_document_catalog(write_catalog(tmp_path, data))


def test_unknown_field_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_catalog())
    data["documents"][0]["unexpected"] = "not allowed"

    with pytest.raises(ValidationError):
        load_document_catalog(write_catalog(tmp_path, data))
