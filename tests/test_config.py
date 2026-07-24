from __future__ import annotations

import json

import pytest

from mille_euros_transcript.config import load_config


def test_load_config_applies_defaults(tmp_path):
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

    config = load_config(config_path)

    assert config.paths.log_dir.name == "logs"
    assert config.paths.output_dir.name == "out"
    assert config.request_timeout_seconds == 60
    assert config.transcription_provider == "local"
    assert config.openai_transcription_model == "gpt-4o-transcribe"
    assert config.notion_properties.answer == "Réponse"
    assert "Banco" in config.question_types


def test_load_config_rejects_placeholders(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "rss_url": "RSS_URL_HERE",
                "notion_key": "secret",
                "notion_data_source_id": "data-source",
                "whisper_model": "base",
                "openai_model": "gpt-4o-mini",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="placeholder"):
        load_config(config_path)


def test_load_config_accepts_openai_transcription(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "rss_url": "https://example.com/rss.xml",
                "notion_key": "secret",
                "notion_data_source_id": "data-source",
                "transcription_provider": "openai",
                "whisper_model": "base",
                "openai_transcription_model": "gpt-4o-mini-transcribe",
                "openai_model": "gpt-4o-mini",
            }
        ),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.transcription_provider == "openai"
    assert config.openai_transcription_model == "gpt-4o-mini-transcribe"


def test_load_config_rejects_unknown_transcription_provider(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "rss_url": "https://example.com/rss.xml",
                "notion_key": "secret",
                "notion_data_source_id": "data-source",
                "transcription_provider": "unknown",
                "whisper_model": "base",
                "openai_model": "gpt-4o-mini",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="transcription_provider"):
        load_config(config_path)
