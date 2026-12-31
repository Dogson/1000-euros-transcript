from __future__ import annotations

import json
from pathlib import Path

import pytest

from mille_euros_transcript.config import load_config, load_quota_settings


REQUIRED_ENV = {
    "OPENCODE_API_KEY": "opencode-secret",
    "RADIOFRANCE_API_KEY": "radiofrance-secret",
    "OPENAI_API_KEY": "openai-secret",
}


def test_load_config_applies_defaults(tmp_path):
    config_path = _write_minimal_config(tmp_path)

    config = load_config(config_path, REQUIRED_ENV)

    assert config.paths.log_dir.name == "logs"
    assert config.paths.output_dir.name == "output"
    assert config.opencode_api_key == "opencode-secret"
    assert config.openai_api_key == "openai-secret"
    assert config.radiofrance_api_key == "radiofrance-secret"
    assert "opencode-secret" not in repr(config)
    assert "openai-secret" not in repr(config)
    assert "radiofrance-secret" not in repr(config)
    assert config.opencode_model == "deepseek-v4.1-flash"
    assert config.request_timeout_seconds == 60
    assert config.extraction_timeout_seconds == 300
    assert config.transcription_provider == "openai"
    assert config.openai_transcription_model == "gpt-4o-transcribe"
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
                "whisper_model": "base",
                "opencode_model": "deepseek-v4.1-flash",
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
                "radiofrance_show_url": "https://example.com/show",
                "transcription_provider": "openai",
                "whisper_model": "base",
                "openai_transcription_model": "gpt-4o-mini-transcribe",
                "opencode_model": "deepseek-v4.1-flash",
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
                "radiofrance_show_url": "https://example.com/show",
                "transcription_provider": "openai",
                "opencode_model": "deepseek-v4.1-flash",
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
                "radiofrance_show_url": "https://example.com/show",
                "transcription_provider": "unknown",
                "whisper_model": "base",
                "opencode_model": "deepseek-v4.1-flash",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="transcription_provider"):
        load_config(config_path, REQUIRED_ENV)


def test_load_config_requires_opencode_api_key(tmp_path):
    config_path = _write_minimal_config(tmp_path)

    with pytest.raises(ValueError, match="OPENCODE_API_KEY"):
        load_config(config_path, {"OPENAI_API_KEY": "openai-secret"})


def test_load_config_requires_radiofrance_api_key(tmp_path):
    config_path = _write_minimal_config(tmp_path)

    with pytest.raises(ValueError, match="RADIOFRANCE_API_KEY"):
        load_config(
            config_path,
            {
                "OPENCODE_API_KEY": "opencode-secret",
                "OPENAI_API_KEY": "openai-secret",
            },
        )


def test_load_config_requires_openai_api_key_for_openai_transcription(tmp_path):
    config_path = _write_minimal_config(tmp_path)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        load_config(
            config_path,
            {
                "OPENCODE_API_KEY": "opencode-secret",
                "RADIOFRANCE_API_KEY": "radiofrance-secret",
            },
        )


def test_local_transcription_does_not_require_openai_api_key(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "radiofrance_show_url": "https://example.com/show",
                "transcription_provider": "local",
                "opencode_model": "deepseek-v4.1-flash",
            }
        ),
        encoding="utf-8",
    )

    config = load_config(
        config_path,
        {
            "OPENCODE_API_KEY": "opencode-secret",
            "RADIOFRANCE_API_KEY": "radiofrance-secret",
        },
    )

    assert config.openai_api_key is None


def test_load_config_accepts_openapi_settings(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "radiofrance_show_url": "https://example.com/custom-show",
                "openapi_page_size": 100,
                "openapi_call_budget": 750,
                "whisper_model": "base",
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
                "whisper_model": "base",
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
                "whisper_model": "base",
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
        "RADIOFRANCE_API_KEY=dotenv-radiofrance-secret\n"
        "OPENAI_API_KEY=dotenv-openai-secret\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("RADIOFRANCE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    config = load_config(config_path, env_path=env_path)

    assert config.opencode_api_key == "dotenv-opencode-secret"
    assert config.radiofrance_api_key == "dotenv-radiofrance-secret"
    assert config.openai_api_key == "dotenv-openai-secret"


def test_process_environment_overrides_dotenv(tmp_path, monkeypatch):
    config_path = _write_minimal_config(tmp_path)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "OPENCODE_API_KEY=dotenv-opencode-secret\n"
        "RADIOFRANCE_API_KEY=dotenv-radiofrance-secret\n"
        "OPENAI_API_KEY=dotenv-openai-secret\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENCODE_API_KEY", "process-opencode-secret")
    monkeypatch.setenv("RADIOFRANCE_API_KEY", "process-radiofrance-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "process-openai-secret")

    config = load_config(config_path, env_path=env_path)

    assert config.opencode_api_key == "process-opencode-secret"
    assert config.radiofrance_api_key == "process-radiofrance-secret"
    assert config.openai_api_key == "process-openai-secret"


def test_load_config_applies_local_transcription_defaults(tmp_path):
    config = load_config(_write_minimal_config(tmp_path), REQUIRED_ENV)

    local = config.local_transcription
    assert local.engine == "whisper"
    assert local.primary_model == Path("models/cohere-transcribe-2.0-nano-Q8_0.gguf")
    assert local.fallback_model == Path("models/cohere-transcribe-2.0-Q8_0.gguf")
    assert local.language == "fr"
    assert local.backend == "auto"
    assert local.primary_transcript_style == "clean"
    assert local.fallback_transcript_style == "clean"


def test_load_config_accepts_transcribe_cpp_configuration(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "radiofrance_show_url": "https://example.com/show",
                "transcription_provider": "local",
                "whisper_model": "base",
                "opencode_model": "deepseek-v4.1-flash",
                "local_transcription": {
                    "engine": "transcribe_cpp",
                    "primary_model": "custom/primary.gguf",
                    "fallback_model": None,
                    "language": "FR",
                    "backend": "vulkan",
                    "primary_transcript_style": "verbatim",
                    "fallback_transcript_style": None,
                },
            }
        ),
        encoding="utf-8",
    )

    config = load_config(config_path, REQUIRED_ENV)

    local = config.local_transcription
    assert config.transcription_provider == "local"
    assert config.openai_api_key is None
    assert local.engine == "transcribe_cpp"
    assert local.primary_model == Path("custom/primary.gguf")
    assert local.fallback_model is None
    assert local.language == "fr"
    assert local.backend == "vulkan"
    assert local.primary_transcript_style == "verbatim"
    assert local.fallback_transcript_style is None


@pytest.mark.parametrize(
    "section, message",
    [
        ({"engine": "unknown"}, "local_transcription.engine"),
        ({"backend": "cuda"}, "local_transcription.backend"),
        ({"primary_transcript_style": "fancy"}, "local_transcription.primary_transcript_style"),
        ({"fallback_transcript_style": "fancy"}, "local_transcription.fallback_transcript_style"),
        ({"primary_model": "PRIMARY_MODEL_HERE"}, "placeholder"),
        ({"primary_model": ""}, "primary_model"),
        ({"language": 42}, "local_transcription.language"),
        (["not", "an", "object"], "must be an object"),
    ],
)
def test_load_config_rejects_invalid_local_transcription_settings(
    tmp_path, section, message
):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "radiofrance_show_url": "https://example.com/show",
                "whisper_model": "base",
                "opencode_model": "deepseek-v4.1-flash",
                "local_transcription": section,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        load_config(config_path, REQUIRED_ENV)


def test_load_config_accepts_special_episodes_settings(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "radiofrance_show_url": "https://example.com/show",
                "whisper_model": "base",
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
                "whisper_model": "base",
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
                "whisper_model": "base",
                "opencode_model": "deepseek-v4.1-flash",
            }
        ),
        encoding="utf-8",
    )

    return config_path
