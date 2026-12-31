from __future__ import annotations

import json
from pathlib import Path

import pytest

from mille_euros_transcript.config import load_config, load_quota_settings


REQUIRED_ENV = {
    "OPENCODE_API_KEY": "opencode-secret",
    "RADIOFRANCE_API_KEY": "radiofrance-secret",
}


def test_load_config_applies_defaults(tmp_path):
    config_path = _write_minimal_config(tmp_path)

    config = load_config(config_path, REQUIRED_ENV)

    assert config.paths.log_dir.name == "logs"
    assert config.paths.output_dir.name == "output"
    assert config.opencode_api_key == "opencode-secret"
    assert config.radiofrance_api_key == "radiofrance-secret"
    assert "opencode-secret" not in repr(config)
    assert "radiofrance-secret" not in repr(config)
    assert config.opencode_model == "deepseek-v4.1-flash"
    assert config.request_timeout_seconds == 60
    assert config.extraction_timeout_seconds == 300
    assert config.radiofrance_show_url == "https://example.com/show"
    assert config.openapi_page_size == 25
    assert config.openapi_call_budget == 900
    assert config.question_types == ["Bleu", "Blanche", "Rouge", "Banco", "Super Banco"]
    assert config.special_episodes.title_keywords == ("jeunes", "enfants")
    assert (
        config.special_episodes.output_file
        == "questions-reponses-special-jeunes.json"
    )


def test_load_config_rejects_placeholders(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "radiofrance_show_url": "SHOW_URL_HERE",
                "opencode_model": "deepseek-v4.1-flash",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="placeholder"):
        load_config(config_path, REQUIRED_ENV)


def test_load_config_requires_opencode_api_key(tmp_path):
    config_path = _write_minimal_config(tmp_path)

    with pytest.raises(ValueError, match="OPENCODE_API_KEY"):
        load_config(config_path, {})


def test_load_config_requires_radiofrance_api_key(tmp_path):
    config_path = _write_minimal_config(tmp_path)

    with pytest.raises(ValueError, match="RADIOFRANCE_API_KEY"):
        load_config(
            config_path,
            {"OPENCODE_API_KEY": "opencode-secret"},
        )


def test_load_config_accepts_openapi_settings(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "radiofrance_show_url": "https://example.com/custom-show",
                "openapi_page_size": 100,
                "openapi_call_budget": 750,
                "opencode_model": "deepseek-v4.1-flash",
            }
        ),
        encoding="utf-8",
    )

    config = load_config(config_path, REQUIRED_ENV)

    assert config.radiofrance_show_url == "https://example.com/custom-show"
    assert config.openapi_page_size == 100
    assert config.openapi_call_budget == 750


@pytest.mark.parametrize(
    "key, value, message",
    [
        ("openapi_page_size", 0, "openapi_page_size"),
        ("openapi_page_size", "50", "openapi_page_size"),
        ("openapi_call_budget", 0, "openapi_call_budget"),
        ("openapi_call_budget", 1001, "openapi_call_budget"),
        ("openapi_call_budget", True, "openapi_call_budget"),
    ],
)
def test_load_config_rejects_invalid_openapi_settings(
    tmp_path, key, value, message
):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "radiofrance_show_url": "https://example.com/show",
                "opencode_model": "deepseek-v4.1-flash",
                key: value,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        load_config(config_path, REQUIRED_ENV)


@pytest.mark.parametrize(
    "secret_key",
    ["openai_api_key", "opencode_api_key", "radiofrance_api_key"],
)
def test_load_config_rejects_secrets_in_configuration_file(tmp_path, secret_key):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "radiofrance_show_url": "https://example.com/show",
                secret_key: "secret",
                "opencode_model": "deepseek-v4.1-flash",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must not be stored"):
        load_config(config_path, REQUIRED_ENV)


def test_load_config_rejects_non_positive_extraction_timeout(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "radiofrance_show_url": "https://example.com/show",
                "opencode_model": "deepseek-v4.1-flash",
                "extraction_timeout_seconds": 0,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="extraction_timeout_seconds"):
        load_config(config_path, REQUIRED_ENV)


def test_load_config_reads_secrets_from_dotenv(tmp_path, monkeypatch):
    config_path = _write_minimal_config(tmp_path)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "OPENCODE_API_KEY=dotenv-opencode-secret\n"
        "RADIOFRANCE_API_KEY=dotenv-radiofrance-secret\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("RADIOFRANCE_API_KEY", raising=False)

    config = load_config(config_path, env_path=env_path)

    assert config.opencode_api_key == "dotenv-opencode-secret"
    assert config.radiofrance_api_key == "dotenv-radiofrance-secret"


def test_process_environment_overrides_dotenv(tmp_path, monkeypatch):
    config_path = _write_minimal_config(tmp_path)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "OPENCODE_API_KEY=dotenv-opencode-secret\n"
        "RADIOFRANCE_API_KEY=dotenv-radiofrance-secret\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENCODE_API_KEY", "process-opencode-secret")
    monkeypatch.setenv("RADIOFRANCE_API_KEY", "process-radiofrance-secret")

    config = load_config(config_path, env_path=env_path)

    assert config.opencode_api_key == "process-opencode-secret"
    assert config.radiofrance_api_key == "process-radiofrance-secret"


def test_load_config_accepts_special_episodes_settings(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "radiofrance_show_url": "https://example.com/show",
                "opencode_model": "deepseek-v4.1-flash",
                "special_episodes": {
                    "title_keywords": ["ados", "enfants"],
                    "output_file": "questions-reponses-ados.json",
                },
            }
        ),
        encoding="utf-8",
    )

    config = load_config(config_path, REQUIRED_ENV)

    assert config.special_episodes.title_keywords == ("ados", "enfants")
    assert config.special_episodes.output_file == "questions-reponses-ados.json"


@pytest.mark.parametrize(
    "section, message",
    [
        (["not", "an", "object"], "must be an object"),
        ({"title_keywords": "jeunes"}, "special_episodes.title_keywords"),
        ({"title_keywords": []}, "special_episodes.title_keywords"),
        ({"title_keywords": [""]}, "special_episodes.title_keywords"),
        ({"title_keywords": [True]}, "special_episodes.title_keywords"),
        ({"title_keywords": ["KEYWORD_HERE"]}, "placeholder"),
        ({"output_file": ""}, "special_episodes.output_file"),
        ({"output_file": "nested/file.json"}, "without directory components"),
        ({"output_file": "questions-reponses.json"}, "must differ"),
    ],
)
def test_load_config_rejects_invalid_special_episodes_settings(
    tmp_path, section, message
):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "radiofrance_show_url": "https://example.com/show",
                "opencode_model": "deepseek-v4.1-flash",
                "special_episodes": section,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        load_config(config_path, REQUIRED_ENV)


def test_load_quota_settings_does_not_require_secrets(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "openapi_call_budget": 500,
                "paths": {"output_dir": str(tmp_path / "custom-output")},
            }
        ),
        encoding="utf-8",
    )

    settings = load_quota_settings(config_path)

    assert settings.call_budget == 500
    assert settings.output_dir == tmp_path / "custom-output"


def _write_minimal_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "radiofrance_show_url": "https://example.com/show",
                "opencode_model": "deepseek-v4.1-flash",
            }
        ),
        encoding="utf-8",
    )

    return config_path
