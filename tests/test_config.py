from __future__ import annotations

import json
from pathlib import Path

import pytest

from mille_euros_transcript.config import load_config


REQUIRED_ENV = {
    "OPENAI_API_KEY": "openai-secret",
}


def test_load_config_applies_defaults(tmp_path):
    config_path = _write_minimal_config(tmp_path)

    config = load_config(config_path, REQUIRED_ENV)

    assert config.paths.log_dir.name == "logs"
    assert config.paths.output_dir.name == "output"
    assert config.openai_api_key == "openai-secret"
    assert "openai-secret" not in repr(config)
    assert config.request_timeout_seconds == 60
    assert config.transcription_provider == "openai"
    assert config.openai_transcription_model == "gpt-4o-transcribe"
    assert "Banco" in config.question_types


def test_load_config_rejects_placeholders(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "rss_url": "RSS_URL_HERE",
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
                "transcription_provider": "unknown",
                "whisper_model": "base",
                "openai_model": "gpt-4o-mini",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="transcription_provider"):
        load_config(config_path, REQUIRED_ENV)


def test_load_config_requires_openai_api_key(tmp_path):
    config_path = _write_minimal_config(tmp_path)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        load_config(config_path, {})


def test_load_config_rejects_secrets_in_configuration_file(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "rss_url": "https://example.com/rss.xml",
                "openai_api_key": "secret",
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
        "OPENAI_API_KEY=dotenv-openai-secret\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    config = load_config(config_path, env_path=env_path)

    assert config.openai_api_key == "dotenv-openai-secret"


def test_process_environment_overrides_dotenv(tmp_path, monkeypatch):
    config_path = _write_minimal_config(tmp_path)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "OPENAI_API_KEY=dotenv-openai-secret\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "process-openai-secret")

    config = load_config(config_path, env_path=env_path)

    assert config.openai_api_key == "process-openai-secret"


def _write_minimal_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "rss_url": "https://example.com/rss.xml",
                "whisper_model": "base",
                "openai_model": "gpt-4o-mini",
            }
        ),
        encoding="utf-8",
    )

    return config_path
