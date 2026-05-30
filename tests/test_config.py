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
                "database_id": "database",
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
    assert config.notion_properties.answer == "Réponse"
    assert "Banco" in config.question_types


def test_load_config_rejects_placeholders(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "rss_url": "RSS_URL_HERE",
                "notion_key": "secret",
                "database_id": "database",
                "whisper_model": "base",
                "openai_model": "gpt-4o-mini",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="placeholder"):
        load_config(config_path)
