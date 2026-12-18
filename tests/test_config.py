"""运行时配置测试。"""

from __future__ import annotations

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
    assert settings.llm_json_mode is False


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
    ],
)
def test_invalid_values_rejected(field: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        make_settings(**{field: value})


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
