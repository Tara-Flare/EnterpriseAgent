"""企业配置 Schema 测试。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from enterpriseagent.schemas.company import CompanyConfig, load_company_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"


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


def test_load_valid_config() -> None:
    config = load_company_config(CONFIG_PATH)

    assert isinstance(config, CompanyConfig)
    assert config.company.name_zh == "星辰科技"
    assert config.company.employee_count == 100
    assert len(config.departments) == 5
    assert sum(item.employee_count for item in config.departments) == 100
    assert {group.id for group in config.job_level_groups} == {
        "junior",
        "mid_senior",
        "expert",
    }


def test_department_headcount_mismatch_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_config())
    data["departments"][0]["employee_count"] += 1

    with pytest.raises(ValidationError, match="部门人数之和"):
        load_company_config(write_config(tmp_path, data))


def test_missing_job_level_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_config())
    data["job_level_groups"][-1]["levels"].pop()

    with pytest.raises(ValidationError, match="P1 至 P8"):
        load_company_config(write_config(tmp_path, data))


def test_duplicate_job_level_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_config())
    data["job_level_groups"][-1]["levels"][-1] = "P7"

    with pytest.raises(ValidationError, match="P1 至 P8"):
        load_company_config(write_config(tmp_path, data))


def test_negative_accommodation_amount_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_config())
    data["travel"]["accommodation_standards"]["北京"]["junior"] = -1

    with pytest.raises(ValidationError):
        load_company_config(write_config(tmp_path, data))


def test_missing_accommodation_group_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_config())
    del data["travel"]["accommodation_standards"]["北京"]["expert"]

    with pytest.raises(ValidationError, match="住宿标准"):
        load_company_config(write_config(tmp_path, data))


def test_missing_approval_flow_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_config())
    del data["travel"]["approval_flows"]["expert"]

    with pytest.raises(ValidationError, match="审批流程"):
        load_company_config(write_config(tmp_path, data))


def test_invalid_role_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_config())
    data["roles"].append("guest")

    with pytest.raises(ValidationError):
        load_company_config(write_config(tmp_path, data))


def test_unknown_field_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_config())
    data["unexpected_field"] = "not allowed"

    with pytest.raises(ValidationError):
        load_company_config(write_config(tmp_path, data))


def test_missing_policies_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_config())
    del data["policies"]

    with pytest.raises(ValidationError):
        load_company_config(write_config(tmp_path, data))


def test_invalid_policy_value_fails(tmp_path: Path) -> None:
    data = deepcopy(load_raw_config())
    data["policies"]["hr"]["probation_months"] = 0

    with pytest.raises(ValidationError):
        load_company_config(write_config(tmp_path, data))
