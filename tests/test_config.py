"""运行时配置测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import enterpriseagent.config as config_module
from enterpriseagent.config import Settings


def make_settings(**overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "llm_api_key": "sk-test-secret",
        "llm_base_url": "https://api.example.com/v1",
        "llm_model": "test-model",
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)  # type: ignore[call-arg]


def test_default_values() -> None:
    settings = make_settings()

    assert settings.llm_temperature == 0.1
    assert settings.llm_timeout == 60.0
    assert settings.llm_max_retries == 2
    assert settings.llm_max_tokens is None
    assert settings.llm_context_window == 131072
    assert settings.llm_output_reserve_tokens == 4096
    assert settings.llm_input_safety_margin_tokens == 1024
    assert settings.llm_input_budget_tokens is None
    assert settings.llm_history_token_budget == 4096
    assert settings.agent_checkpoint_backend == "none"
    assert settings.agent_session_repository_backend == "memory"
    assert settings.postgres_dsn is None
    assert settings.postgres_pool_min_size == 1
    assert settings.postgres_pool_max_size == 10
    assert settings.llm_json_mode is False


def test_package_has_no_hello_world_scaffold_entrypoint() -> None:
    import enterpriseagent

    assert enterpriseagent.__version__ == "0.1.0"
    assert not hasattr(enterpriseagent, "main")


def test_env_example_has_optional_postgres_config_and_correct_source_file_example() -> None:
    text = (
        Path(__file__).resolve().parents[1] / ".env.example"
    ).read_text(encoding="utf-8")
    for required in (
        "AGENT_CHECKPOINT_BACKEND=none",
        "AGENT_SESSION_REPOSITORY_BACKEND=memory",
        "POSTGRES_DSN=",
        "POSTGRES_POOL_MIN_SIZE=1",
        "POSTGRES_POOL_MAX_SIZE=10",
        "xlsx:data/document_samples/source/FIN-001_travel_standards.xlsx:b44782252f54a92b",
    ):
        assert required in text
    assert "be1972bd4cd999c8" not in text
    assert "RETRIEVAL_SOURCE_FILE_IDS=" in text


def test_base_url_trailing_slash_removed() -> None:
    settings = make_settings(llm_base_url="https://api.example.com/v1/")

    assert settings.llm_base_url == "https://api.example.com/v1"


@pytest.mark.parametrize(
    "field, value",
    [
        ("llm_base_url", "ftp://api.example.com"),
        ("llm_base_url", ""),
        ("llm_model", "   "),
        ("llm_temperature", -0.1),
        ("llm_temperature", 2.1),
        ("llm_timeout", 0),
        ("llm_timeout", -1),
        ("llm_max_retries", -1),
        ("llm_max_tokens", 0),
        ("llm_context_window", 0),
        ("llm_output_reserve_tokens", -1),
        ("llm_input_safety_margin_tokens", -1),
        ("llm_input_budget_tokens", 0),
        ("llm_history_token_budget", 0),
        ("agent_checkpoint_backend", "redis"),
        ("agent_session_repository_backend", "redis"),
        ("postgres_pool_min_size", 0),
        ("postgres_pool_max_size", 0),
    ],
)
def test_invalid_values_rejected(field: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        make_settings(**{field: value})


def test_blank_optional_dashscope_and_rerank_base_urls_become_none() -> None:
    settings = make_settings(
        dashscope_base_url="   ",
        rerank_base_url="",
    )

    assert settings.dashscope_base_url is None
    assert settings.rerank_base_url is None


def test_blank_optional_secret_settings_become_none() -> None:
    settings = make_settings(
        dashscope_api_key="   ",
        rerank_api_key="",
        mysql_init_password="",
        mysql_app_password=" ",
        postgres_dsn="",
    )

    assert settings.dashscope_api_key is None
    assert settings.rerank_api_key is None
    assert settings.mysql_init_password is None
    assert settings.mysql_app_password is None
    assert settings.postgres_dsn is None


def test_api_key_is_masked_in_repr() -> None:
    settings = make_settings()

    assert settings.llm_api_key.get_secret_value() == "sk-test-secret"
    assert str(settings.llm_api_key) == "**********"
    assert "sk-test-secret" not in repr(settings)
    assert "sk-test-secret" not in str(settings)


def test_unknown_attribute_raises() -> None:
    with pytest.raises(AttributeError):
        _ = config_module.not_a_real_setting


def test_settings_are_loaded_lazily_and_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    class DummySettings:
        def __init__(self) -> None:
            calls.append(1)

    monkeypatch.setattr(config_module, "Settings", DummySettings)
    config_module.get_settings.cache_clear()

    assert calls == []
    first = config_module.get_settings()
    second = config_module.get_settings()
    assert first is second
    assert len(calls) == 1
    assert config_module.settings is first

    config_module.get_settings.cache_clear()
