from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import dotenv_values


DEFAULT_CONFIG_PATH = Path("config/config.json")
DEFAULT_ENV_PATH = Path(".env")
PLACEHOLDER_SUFFIX = "_HERE"
TRANSCRIPTION_PROVIDERS = {"local", "openai"}
REQUIRED_SECRET_NAMES = ("NOTION_TOKEN", "OPENAI_API_KEY")
FORBIDDEN_CONFIG_SECRET_KEYS = {
    "notion_key",
    "notion_token",
    "openai_api_key",
}


@dataclass(frozen=True)
class RuntimePaths:
    log_dir: Path = Path("logs")
    output_dir: Path = Path("out")


@dataclass(frozen=True)
class NotionProperties:
    location: str = "Lieu"
    date: str = "Date"
    question: str = "Question"
    answer: str = "Réponse"
    question_type: str = "Type"
    already_asked: str = "Déjà posée"


@dataclass(frozen=True)
class AppConfig:
    rss_url: str
    notion_token: str = field(repr=False)
    openai_api_key: str = field(repr=False)
    notion_data_source_id: str
    transcription_provider: str
    whisper_model: str
    openai_transcription_model: str
    openai_model: str
    request_timeout_seconds: int
    question_types: list[str]
    paths: RuntimePaths
    notion_properties: NotionProperties


def load_config(
    config_path: Path = DEFAULT_CONFIG_PATH,
    environ: Mapping[str, str] | None = None,
    env_path: Path = DEFAULT_ENV_PATH,
) -> AppConfig:
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found at {config_path}. "
            "Copy config/config.sample.json to config/config.json and fill it."
        )

    with config_path.open(encoding="utf-8") as config_file:
        raw_config: dict[str, Any] = json.load(config_file)

    _reject_config_secrets(raw_config)
    environment = _load_environment(environ, env_path)
    secrets = {
        name: _required_environment_string(environment, name)
        for name in REQUIRED_SECRET_NAMES
    }

    request_timeout_seconds = int(raw_config.get("request_timeout_seconds", 60))

    if request_timeout_seconds <= 0:
        raise ValueError("Configuration value request_timeout_seconds must be positive.")

    config = AppConfig(
        rss_url=_required_string(raw_config, "rss_url"),
        notion_token=secrets["NOTION_TOKEN"],
        openai_api_key=secrets["OPENAI_API_KEY"],
        notion_data_source_id=_notion_data_source_id(raw_config),
        transcription_provider=_transcription_provider(raw_config),
        whisper_model=_optional_string(raw_config, "whisper_model", "base"),
        openai_transcription_model=_optional_string(
            raw_config,
            "openai_transcription_model",
            "gpt-4o-transcribe",
        ),
        openai_model=_required_string(raw_config, "openai_model"),
        request_timeout_seconds=request_timeout_seconds,
        question_types=_load_question_types(raw_config),
        paths=_load_runtime_paths(raw_config.get("paths", {})),
        notion_properties=_load_notion_properties(raw_config.get("notion_properties", {})),
    )

    return config


def _load_environment(
    environ: Mapping[str, str] | None,
    env_path: Path,
) -> Mapping[str, str | None]:
    if environ is not None:
        return environ

    dotenv_environment = dotenv_values(env_path) if env_path.is_file() else {}

    return {**dotenv_environment, **os.environ}


def _reject_config_secrets(raw_config: dict[str, Any]) -> None:
    forbidden_keys = sorted(FORBIDDEN_CONFIG_SECRET_KEYS.intersection(raw_config))

    if forbidden_keys:
        formatted_keys = ", ".join(forbidden_keys)
        raise ValueError(
            f"Secrets must not be stored in the configuration file: {formatted_keys}. "
            "Use NOTION_TOKEN and OPENAI_API_KEY environment variables instead."
        )


def _required_environment_string(
    environ: Mapping[str, str | None],
    name: str,
) -> str:
    value = environ.get(name)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing required environment variable: {name}")

    if value.endswith(PLACEHOLDER_SUFFIX):
        raise ValueError(f"Environment variable still uses a placeholder: {name}")

    return value.strip()


def _load_runtime_paths(raw_paths: dict[str, Any]) -> RuntimePaths:
    if not isinstance(raw_paths, dict):
        raise ValueError("Configuration value paths must be an object.")

    return RuntimePaths(
        log_dir=Path(raw_paths.get("log_dir", RuntimePaths.log_dir)),
        output_dir=Path(raw_paths.get("output_dir", RuntimePaths.output_dir)),
    )


def _load_notion_properties(raw_properties: dict[str, Any]) -> NotionProperties:
    if not isinstance(raw_properties, dict):
        raise ValueError("Configuration value notion_properties must be an object.")

    defaults = NotionProperties()

    return NotionProperties(
        location=str(raw_properties.get("location", defaults.location)),
        date=str(raw_properties.get("date", defaults.date)),
        question=str(raw_properties.get("question", defaults.question)),
        answer=str(raw_properties.get("answer", defaults.answer)),
        question_type=str(raw_properties.get("question_type", defaults.question_type)),
        already_asked=str(raw_properties.get("already_asked", defaults.already_asked)),
    )


def _load_question_types(raw_config: dict[str, Any]) -> list[str]:
    raw_question_types = raw_config.get(
        "question_types",
        ["Bleu", "Blanche", "Rouge", "Repêchage", "Banco", "Super Banco"],
    )

    if not isinstance(raw_question_types, list) or not raw_question_types:
        raise ValueError("Configuration value question_types must be a non-empty list.")

    question_types = [str(item).strip() for item in raw_question_types]

    if any(not item for item in question_types):
        raise ValueError("Configuration value question_types cannot contain empty values.")

    return question_types


def _transcription_provider(raw_config: dict[str, Any]) -> str:
    provider = _optional_string(raw_config, "transcription_provider", "openai").lower()

    if provider not in TRANSCRIPTION_PROVIDERS:
        allowed_providers = ", ".join(sorted(TRANSCRIPTION_PROVIDERS))
        raise ValueError(
            f"Configuration value transcription_provider must be one of: {allowed_providers}."
        )

    return provider


def _notion_data_source_id(raw_config: dict[str, Any]) -> str:
    value = raw_config.get("notion_data_source_id")

    if isinstance(value, str) and value.strip():
        if value.endswith(PLACEHOLDER_SUFFIX):
            raise ValueError("Configuration value still uses a placeholder: notion_data_source_id")

        return value.strip()

    return _required_string(raw_config, "database_id")


def _optional_string(raw_config: dict[str, Any], key: str, default: str) -> str:
    value = raw_config.get(key, default)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Configuration value {key} must be a non-empty string.")

    if value.endswith(PLACEHOLDER_SUFFIX):
        raise ValueError(f"Configuration value still uses a placeholder: {key}")

    return value.strip()


def _required_string(raw_config: dict[str, Any], key: str) -> str:
    value = raw_config.get(key)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing required configuration value: {key}")

    if value.endswith(PLACEHOLDER_SUFFIX):
        raise ValueError(f"Configuration value still uses a placeholder: {key}")

    return value.strip()
