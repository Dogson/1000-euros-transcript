from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from .output import (
    DEFAULT_SPECIAL_OUTPUT_FILE_NAME,
    DEFAULT_SPECIAL_TITLE_KEYWORDS,
    OUTPUT_FILE_NAME,
)
from .quota import DEFAULT_CALL_BUDGET, MAX_CALL_BUDGET


DEFAULT_CONFIG_PATH = Path("config/config.json")
DEFAULT_ENV_PATH = Path(".env")
PLACEHOLDER_SUFFIX = "_HERE"
DEFAULT_RADIOFRANCE_SHOW_URL = (
    "https://www.radiofrance.fr/franceinter/podcasts/le-jeu-des-1000"
)
DEFAULT_OPENAPI_PAGE_SIZE = 25
TRANSCRIPTION_PROVIDERS = {"local", "openai"}
LOCAL_TRANSCRIPTION_ENGINES = {"whisper", "transcribe_cpp"}
LOCAL_TRANSCRIPTION_BACKENDS = {"auto", "vulkan", "cpu"}
TRANSCRIPT_STYLES = {"clean", "verbatim"}
DEFAULT_PRIMARY_MODEL_PATH = "models/cohere-transcribe-2.0-nano-Q8_0.gguf"
DEFAULT_FALLBACK_MODEL_PATH = "models/cohere-transcribe-2.0-Q8_0.gguf"
REQUIRED_SECRET_NAMES = ("OPENCODE_API_KEY", "RADIOFRANCE_API_KEY")
FORBIDDEN_CONFIG_SECRET_KEYS = {
    "opencode_api_key",
    "openai_api_key",
    "radiofrance_api_key",
}


@dataclass(frozen=True)
class RuntimePaths:
    log_dir: Path = Path("logs")
    output_dir: Path = Path("output")


@dataclass(frozen=True)
class LocalTranscriptionConfig:
    engine: str = "whisper"
    primary_model: Path = Path(DEFAULT_PRIMARY_MODEL_PATH)
    fallback_model: Path | None = Path(DEFAULT_FALLBACK_MODEL_PATH)
    language: str | None = "fr"
    backend: str = "auto"
    primary_transcript_style: str | None = "clean"
    fallback_transcript_style: str | None = "clean"


@dataclass(frozen=True)
class SpecialEpisodesConfig:
    title_keywords: tuple[str, ...] = DEFAULT_SPECIAL_TITLE_KEYWORDS
    output_file: str = DEFAULT_SPECIAL_OUTPUT_FILE_NAME


@dataclass(frozen=True)
class QuotaSettings:
    output_dir: Path
    call_budget: int


@dataclass(frozen=True)
class AppConfig:
    opencode_api_key: str = field(repr=False)
    openai_api_key: str | None = field(repr=False)
    transcription_provider: str
    whisper_model: str
    openai_transcription_model: str
    opencode_model: str
    request_timeout_seconds: int
    question_types: list[str]
    paths: RuntimePaths
    extraction_timeout_seconds: int = 300
    local_transcription: LocalTranscriptionConfig = field(
        default_factory=LocalTranscriptionConfig
    )
    radiofrance_show_url: str = DEFAULT_RADIOFRANCE_SHOW_URL
    radiofrance_api_key: str | None = field(default=None, repr=False)
    openapi_page_size: int = DEFAULT_OPENAPI_PAGE_SIZE
    openapi_call_budget: int = DEFAULT_CALL_BUDGET
    special_episodes: SpecialEpisodesConfig = field(
        default_factory=SpecialEpisodesConfig
    )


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
    transcription_provider = _transcription_provider(raw_config)
    secrets = {
        name: _required_environment_string(environment, name)
        for name in REQUIRED_SECRET_NAMES
    }
    openai_api_key: str | None = None

    if transcription_provider == "openai":
        openai_api_key = _required_environment_string(environment, "OPENAI_API_KEY")

    request_timeout_seconds = int(raw_config.get("request_timeout_seconds", 60))

    if request_timeout_seconds <= 0:
        raise ValueError("Configuration value request_timeout_seconds must be positive.")

    extraction_timeout_seconds = int(raw_config.get("extraction_timeout_seconds", 300))

    if extraction_timeout_seconds <= 0:
        raise ValueError("Configuration value extraction_timeout_seconds must be positive.")

    config = AppConfig(
        opencode_api_key=secrets["OPENCODE_API_KEY"],
        openai_api_key=openai_api_key,
        radiofrance_api_key=secrets["RADIOFRANCE_API_KEY"],
        transcription_provider=transcription_provider,
        whisper_model=_optional_string(raw_config, "whisper_model", "base"),
        openai_transcription_model=_optional_string(
            raw_config,
            "openai_transcription_model",
            "gpt-4o-transcribe",
        ),
        opencode_model=_required_string(raw_config, "opencode_model"),
        request_timeout_seconds=request_timeout_seconds,
        extraction_timeout_seconds=extraction_timeout_seconds,
        question_types=_load_question_types(raw_config),
        paths=_load_runtime_paths(raw_config.get("paths", {})),
        local_transcription=_load_local_transcription(raw_config),
        radiofrance_show_url=_required_string(raw_config, "radiofrance_show_url"),
        openapi_page_size=_positive_int(
            raw_config,
            "openapi_page_size",
            DEFAULT_OPENAPI_PAGE_SIZE,
        ),
        openapi_call_budget=_openapi_call_budget(raw_config),
        special_episodes=_load_special_episodes(raw_config),
    )

    return config


def load_quota_settings(
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> QuotaSettings:
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found at {config_path}. "
            "Copy config/config.sample.json to config/config.json and fill it."
        )

    with config_path.open(encoding="utf-8") as config_file:
        raw_config: dict[str, Any] = json.load(config_file)

    _reject_config_secrets(raw_config)
    return QuotaSettings(
        output_dir=_load_runtime_paths(raw_config.get("paths", {})).output_dir,
        call_budget=_openapi_call_budget(raw_config),
    )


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
            "Use environment variables instead."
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


def _load_special_episodes(raw_config: dict[str, Any]) -> SpecialEpisodesConfig:
    raw_section = raw_config.get("special_episodes", {})
    if raw_section is None:
        raw_section = {}

    if not isinstance(raw_section, dict):
        raise ValueError("Configuration value special_episodes must be an object.")

    title_keywords = _special_episode_keywords(raw_section)
    output_file = _special_episode_string(
        raw_section,
        "output_file",
        DEFAULT_SPECIAL_OUTPUT_FILE_NAME,
    )
    output_path = Path(output_file)

    if (
        output_path.name != output_file
        or "/" in output_file
        or "\\" in output_file
        or output_file in {".", ".."}
    ):
        raise ValueError(
            "Configuration value special_episodes.output_file must be a file name "
            "without directory components."
        )

    if output_file == OUTPUT_FILE_NAME:
        raise ValueError(
            "Configuration value special_episodes.output_file must differ from "
            f"{OUTPUT_FILE_NAME}."
        )

    return SpecialEpisodesConfig(
        title_keywords=title_keywords,
        output_file=output_file,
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


def _positive_int(raw_config: dict[str, Any], key: str, default: int) -> int:
    value = raw_config.get(key, default)

    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"Configuration value {key} must be a positive integer.")

    return value


def _openapi_call_budget(raw_config: dict[str, Any]) -> int:
    value = _positive_int(raw_config, "openapi_call_budget", DEFAULT_CALL_BUDGET)

    if value > MAX_CALL_BUDGET:
        raise ValueError(
            "Configuration value openapi_call_budget must be between 1 and "
            f"{MAX_CALL_BUDGET}."
        )

    return value


def _transcription_provider(raw_config: dict[str, Any]) -> str:
    provider = _optional_string(raw_config, "transcription_provider", "openai").lower()

    if provider not in TRANSCRIPTION_PROVIDERS:
        allowed_providers = ", ".join(sorted(TRANSCRIPTION_PROVIDERS))
        raise ValueError(
            f"Configuration value transcription_provider must be one of: {allowed_providers}."
        )

    return provider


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


def _load_local_transcription(raw_config: dict[str, Any]) -> LocalTranscriptionConfig:
    raw_section = raw_config.get("local_transcription", {})
    if raw_section is None:
        raw_section = {}

    if not isinstance(raw_section, dict):
        raise ValueError("Configuration value local_transcription must be an object.")

    engine = _section_string(raw_section, "engine", "whisper").lower()
    if engine not in LOCAL_TRANSCRIPTION_ENGINES:
        allowed = ", ".join(sorted(LOCAL_TRANSCRIPTION_ENGINES))
        raise ValueError(
            f"Configuration value local_transcription.engine must be one of: {allowed}."
        )

    backend = _section_string(raw_section, "backend", "auto").lower()
    if backend not in LOCAL_TRANSCRIPTION_BACKENDS:
        allowed = ", ".join(sorted(LOCAL_TRANSCRIPTION_BACKENDS))
        raise ValueError(
            f"Configuration value local_transcription.backend must be one of: {allowed}."
        )

    primary_model = Path(
        _section_string(raw_section, "primary_model", DEFAULT_PRIMARY_MODEL_PATH)
    )
    fallback_model = _optional_model_path(
        raw_section.get("fallback_model", DEFAULT_FALLBACK_MODEL_PATH),
        "fallback_model",
    )
    language = _optional_section_string(raw_section.get("language", "fr"), "language")
    primary_style = _transcript_style(
        raw_section.get("primary_transcript_style", "clean"),
        "primary_transcript_style",
    )
    fallback_style = _transcript_style(
        raw_section.get("fallback_transcript_style", "clean"),
        "fallback_transcript_style",
    )

    return LocalTranscriptionConfig(
        engine=engine,
        primary_model=primary_model,
        fallback_model=fallback_model,
        language=language.lower() if language is not None else None,
        backend=backend,
        primary_transcript_style=primary_style,
        fallback_transcript_style=fallback_style,
    )


def _special_episode_keywords(section: dict[str, Any]) -> tuple[str, ...]:
    raw_keywords = section.get("title_keywords", list(DEFAULT_SPECIAL_TITLE_KEYWORDS))

    if not isinstance(raw_keywords, list) or not raw_keywords:
        raise ValueError(
            "Configuration value special_episodes.title_keywords must be a non-empty "
            "list."
        )

    keywords: list[str] = []

    for raw_keyword in raw_keywords:
        if not isinstance(raw_keyword, str) or not raw_keyword.strip():
            raise ValueError(
                "Configuration value special_episodes.title_keywords must contain "
                "non-empty strings."
            )

        if raw_keyword.endswith(PLACEHOLDER_SUFFIX):
            raise ValueError(
                "Configuration value still uses a placeholder: "
                "special_episodes.title_keywords"
            )

        keywords.append(raw_keyword.strip())

    return tuple(keywords)


def _special_episode_string(
    section: dict[str, Any],
    key: str,
    default: str,
) -> str:
    value = section.get(key, default)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Configuration value special_episodes.{key} must be a non-empty string."
        )

    if value.endswith(PLACEHOLDER_SUFFIX):
        raise ValueError(
            f"Configuration value still uses a placeholder: special_episodes.{key}"
        )

    return value.strip()


def _section_string(section: dict[str, Any], key: str, default: str) -> str:
    value = section.get(key, default)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Configuration value local_transcription.{key} must be a non-empty string."
        )

    if value.endswith(PLACEHOLDER_SUFFIX):
        raise ValueError(
            f"Configuration value still uses a placeholder: local_transcription.{key}"
        )

    return value.strip()


def _optional_section_string(value: Any, key: str) -> str | None:
    if value is None:
        return None

    if not isinstance(value, str):
        raise ValueError(
            f"Configuration value local_transcription.{key} must be a string or null."
        )

    stripped = value.strip()
    if not stripped:
        return None

    if stripped.endswith(PLACEHOLDER_SUFFIX):
        raise ValueError(
            f"Configuration value still uses a placeholder: local_transcription.{key}"
        )

    return stripped


def _optional_model_path(value: Any, key: str) -> Path | None:
    stripped = _optional_section_string(value, key)

    return Path(stripped) if stripped is not None else None


def _transcript_style(value: Any, key: str) -> str | None:
    stripped = _optional_section_string(value, key)

    if stripped is None:
        return None

    style = stripped.lower()
    if style not in TRANSCRIPT_STYLES:
        allowed = ", ".join(sorted(TRANSCRIPT_STYLES))
        raise ValueError(
            f"Configuration value local_transcription.{key} must be one of: {allowed}."
        )

    return style
