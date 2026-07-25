from __future__ import annotations

import json

import pytest

from mille_euros_transcript.config import load_config


REQUIRED_ENV = {
    "NOTION_TOKEN": "notion-secret",
    "OPENAI_API_KEY": "openai-secret",
}


def test_load_config_applies_defaults(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "rss_url": "https://example.com/rss.xml",
                "notion_data_source_id": "data-source",
                "whisper_model": "base",
                "openai_model": "gpt-4o-mini",
            }
        ),
        encoding="utf-8",
    )

    config = load_config(config_path, REQUIRED_ENV)

    assert config.paths.log_dir.name == "logs"
    assert config.paths.output_dir.name == "out"
    assert config.notion_token == "notion-secret"
    assert config.openai_api_key == "openai-secret"
    assert "notion-secret" not in repr(config)
    assert "openai-secret" not in repr(config)
    assert config.request_timeout_seconds == 60
    assert config.transcription_provider == "openai"
    assert config.openai_transcription_model == "gpt-4o-transcribe"
    assert config.notion_properties.answer == "Réponse"
    assert "Banco" in config.question_types


def test_load_config_rejects_placeholders(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "rss_url": "RSS_URL_HERE",
                "notion_data_source_id": "data-source",
                "whisper_model": "base",
                "openai_model": "gpt-4o-mini",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="placeholder"):
        load_config(config_path, REQUIRED_ENV)


def test_load_config_accepts_openai_transcription(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "rss_url": "https://example.com/rss.xml",
                "notion_data_source_id": "data-source",
                "transcription_provider": "openai",
                "whisper_model": "base",
                "openai_transcription_model": "gpt-4o-mini-transcribe",
                "openai_model": "gpt-4o-mini",
            }
        ),
        encoding="utf-8",
    )

    config = load_config(config_path, REQUIRED_ENV)

    assert config.transcription_provider == "openai"
    assert config.openai_transcription_model == "gpt-4o-mini-transcribe"


def test_openai_transcription_does_not_require_whisper_model(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "rss_url": "https://example.com/rss.xml",
                "notion_data_source_id": "data-source",
                "transcription_provider": "openai",
                "openai_model": "gpt-4o-mini",
            }
        ),
        encoding="utf-8",
    )

    config = load_config(config_path, REQUIRED_ENV)

    assert config.transcription_provider == "openai"
    assert config.whisper_model == "base"


def test_load_config_rejects_unknown_transcription_provider(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "rss_url": "https://example.com/rss.xml",
                "notion_data_source_id": "data-source",
                "transcription_provider": "unknown",
                "whisper_model": "base",
                "openai_model": "gpt-4o-mini",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="transcription_provider"):
        load_config(config_path, REQUIRED_ENV)


@pytest.mark.parametrize("missing_secret", ["NOTION_TOKEN", "OPENAI_API_KEY"])
def test_load_config_requires_environment_secrets(tmp_path, missing_secret):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "rss_url": "https://example.com/rss.xml",
                "notion_data_source_id": "data-source",
                "whisper_model": "base",
                "openai_model": "gpt-4o-mini",
            }
        ),
        encoding="utf-8",
    )
    environment = dict(REQUIRED_ENV)
    del environment[missing_secret]

    with pytest.raises(ValueError, match=missing_secret):
        load_config(config_path, environment)


def test_load_config_rejects_secrets_in_configuration_file(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "rss_url": "https://example.com/rss.xml",
                "notion_key": "secret",
                "notion_data_source_id": "data-source",
                "whisper_model": "base",
                "openai_model": "gpt-4o-mini",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must not be stored"):
        load_config(config_path, REQUIRED_ENV)


def test_load_config_reads_secrets_from_dotenv(tmp_path, monkeypatch):
    config_path = _write_minimal_config(tmp_path)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "NOTION_TOKEN=dotenv-notion-secret\n"
        "OPENAI_API_KEY=dotenv-openai-secret\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("NOTION_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    config = load_config(config_path, env_path=env_path)

    assert config.notion_token == "dotenv-notion-secret"
    assert config.openai_api_key == "dotenv-openai-secret"


def test_process_environment_overrides_dotenv(tmp_path, monkeypatch):
    config_path = _write_minimal_config(tmp_path)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "NOTION_TOKEN=dotenv-notion-secret\n"
        "OPENAI_API_KEY=dotenv-openai-secret\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("NOTION_TOKEN", "process-notion-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "process-openai-secret")

    config = load_config(config_path, env_path=env_path)

    assert config.notion_token == "process-notion-secret"
    assert config.openai_api_key == "process-openai-secret"


def _write_minimal_config(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "rss_url": "https://example.com/rss.xml",
                "notion_data_source_id": "data-source",
                "whisper_model": "base",
                "openai_model": "gpt-4o-mini",
            }
        ),
        encoding="utf-8",
    )

    return config_path
