from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_CONFIG_PATH = Path("config/config.json")
PLACEHOLDER_SUFFIX = "_HERE"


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
    notion_key: str
    database_id: str
    whisper_model: str
    openai_model: str
    request_timeout_seconds: int
    question_types: list[str]
    paths: RuntimePaths
    notion_properties: NotionProperties


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found at {config_path}. "
            "Copy config/config.sample.json to config/config.json and fill it."
        )

    with config_path.open(encoding="utf-8") as config_file:
        raw_config: dict[str, Any] = json.load(config_file)

    request_timeout_seconds = int(raw_config.get("request_timeout_seconds", 60))

    if request_timeout_seconds <= 0:
        raise ValueError("Configuration value request_timeout_seconds must be positive.")

    config = AppConfig(
        rss_url=_required_string(raw_config, "rss_url"),
        notion_key=_required_string(raw_config, "notion_key"),
        database_id=_required_string(raw_config, "database_id"),
        whisper_model=_required_string(raw_config, "whisper_model"),
        openai_model=_required_string(raw_config, "openai_model"),
        request_timeout_seconds=request_timeout_seconds,
        question_types=_load_question_types(raw_config),
        paths=_load_runtime_paths(raw_config.get("paths", {})),
        notion_properties=_load_notion_properties(raw_config.get("notion_properties", {})),
    )

    return config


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


def _required_string(raw_config: dict[str, Any], key: str) -> str:
    value = raw_config.get(key)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing required configuration value: {key}")

    if value.endswith(PLACEHOLDER_SUFFIX):
        raise ValueError(f"Configuration value still uses a placeholder: {key}")

    return value.strip()
