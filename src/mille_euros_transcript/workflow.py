from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path
from typing import Any

from openai import OpenAI

from .audio import (
    download_audio_file,
    get_audio_file_suffix,
    transcribe_audio_file,
    transcribe_audio_file_with_openai,
)
from .config import (
    DEFAULT_CONFIG_PATH,
    AppConfig,
    load_config,
    load_quota_settings,
)
from .extraction import create_opencode_go_client, extract_questions_and_answers
from .local_asr import transcribe_audio_file_with_transcribe_cpp
from .logging_config import configure_logging
from .openapi import PARIS_TIMEZONE, CatalogEpisode, RadioFranceOpenApiClient
from .output import (
    append_episode_to_output,
    get_output_file_path,
    get_output_file_path_for_title,
    get_processed_episode_keys,
    get_special_output_file_path,
)
from .quota import (
    OpenApiQuotaGuard,
    QuotaStatus,
    get_quota_state_path,
)
from .transcripts import fetch_radiofrance_transcript


class EpisodeUnavailableError(RuntimeError):
    """Raised when an episode has neither an audio URL nor a transcript."""


def run(config_path: Path = DEFAULT_CONFIG_PATH) -> int:
    config = load_config(config_path)
    configure_logging(config.paths.log_dir)
    config.paths.output_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Configuration loaded from %s.", config_path)

    quota = _build_quota_guard(config)
    api_client = _build_api_client(config, quota)
    processed_source_ids, legacy_dates = get_processed_episode_keys(
        *_get_output_paths(config)
    )

    _log_quota_status(quota, "Before daily run")
    logging.info(
        "Fetching the latest episode from Radio France Open API for %s.",
        config.radiofrance_show_url,
    )

    latest_episode = next(
        api_client.iter_episodes(
            config.radiofrance_show_url,
            page_size=1,
        ),
        None,
    )

    if latest_episode is None:
        logging.info("Radio France Open API returned no episodes.")
        return 0

    if _is_episode_processed(
        latest_episode,
        processed_source_ids,
        legacy_dates,
    ):
        logging.info(
            "Latest episode %s is already present in the output file.",
            latest_episode.source_id,
        )
        return 0

    try:
        _process_episode(latest_episode, config, config.paths.output_dir)
    except EpisodeUnavailableError as exc:
        logging.warning("%s", exc)
        return 0

    _log_quota_status(quota, "After daily run")
    return 1


def backfill(
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    limit: int,
    from_date: dt.date | None = None,
    to_date: dt.date | None = None,
    dry_run: bool = False,
) -> int:
    if limit < 1:
        raise ValueError("Backfill limit must be at least 1.")

    if from_date is not None and to_date is not None and from_date > to_date:
        raise ValueError("Backfill from_date must be on or before to_date.")

    config = load_config(config_path)
    configure_logging(config.paths.log_dir)
    config.paths.output_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Configuration loaded from %s.", config_path)

    quota = _build_quota_guard(config)
    api_client = _build_api_client(config, quota)
    processed_source_ids, legacy_dates = get_processed_episode_keys(
        *_get_output_paths(config)
    )

    _log_quota_status(quota, "Before backfill")
    logging.info(
        "Starting backfill for %s (limit=%d, from_date=%s, to_date=%s, dry_run=%s).",
        config.radiofrance_show_url,
        limit,
        from_date.isoformat() if from_date else "none",
        to_date.isoformat() if to_date else "none",
        dry_run,
    )

    processed_count = 0

    for episode in api_client.iter_episodes(
        config.radiofrance_show_url,
        page_size=config.openapi_page_size,
    ):
        episode_date = episode.published_date

        if from_date is not None and episode_date < from_date:
            logging.info(
                "Reached date lower bound %s at episode %s; stopping pagination.",
                from_date.isoformat(),
                episode.source_id,
            )
            break

        if to_date is not None and episode_date > to_date:
            continue

        if _is_episode_processed(episode, processed_source_ids, legacy_dates):
            continue

        if dry_run:
            logging.info(
                "[dry-run] Would process episode %s (%s | %s).",
                episode.source_id,
                episode_date.isoformat(),
                episode.title,
            )
            processed_count += 1
        else:
            try:
                _process_episode(episode, config, config.paths.output_dir)
            except EpisodeUnavailableError as exc:
                logging.warning("Skipping episode %s: %s", episode.source_id, exc)
                continue

            processed_source_ids.add(episode.source_id)
            processed_count += 1

        if processed_count >= limit:
            break

    logging.info(
        "Backfill finished: %d episode(s) %s.",
        processed_count,
        "selected" if dry_run else "processed",
    )
    _log_quota_status(quota, "After backfill")
    return processed_count


def get_quota_status(config_path: Path = DEFAULT_CONFIG_PATH) -> QuotaStatus:
    settings = load_quota_settings(config_path)
    quota = OpenApiQuotaGuard(
        get_quota_state_path(settings.output_dir),
        call_budget=settings.call_budget,
    )
    return quota.status()


def _build_quota_guard(config: AppConfig) -> OpenApiQuotaGuard:
    return OpenApiQuotaGuard(
        get_quota_state_path(config.paths.output_dir),
        call_budget=config.openapi_call_budget,
    )


def _build_api_client(
    config: AppConfig,
    quota: OpenApiQuotaGuard,
) -> RadioFranceOpenApiClient:
    if not config.radiofrance_api_key:
        raise ValueError(
            "Missing RADIOFRANCE_API_KEY environment variable for Radio France Open API."
        )

    return RadioFranceOpenApiClient(
        api_key=config.radiofrance_api_key,
        timeout_seconds=config.request_timeout_seconds,
        quota=quota,
    )


def _is_episode_processed(
    episode: CatalogEpisode,
    processed_source_ids: set[str],
    legacy_dates: set[str],
) -> bool:
    if episode.source_id in processed_source_ids:
        return True

    return episode.published_date.isoformat() in legacy_dates


def _get_output_paths(config: AppConfig) -> tuple[Path, Path]:
    return (
        get_output_file_path(config.paths.output_dir),
        get_special_output_file_path(
            config.paths.output_dir,
            config.special_episodes.output_file,
        ),
    )


def _process_episode(
    episode: CatalogEpisode,
    config: AppConfig,
    output_dir: Path,
) -> None:
    logging.info(
        "Processing episode %s (%s | %s).",
        episode.source_id,
        episode.published_date.isoformat(),
        episode.title,
    )

    transcription = fetch_radiofrance_transcript(
        episode.source_id,
        config.request_timeout_seconds,
    )

    if transcription is not None:
        logging.info(
            "Using Radio France transcript for episode %s (%d characters).",
            episode.source_id,
            len(transcription),
        )
    else:
        if not episode.audio_url:
            raise EpisodeUnavailableError(
                f"Episode {episode.source_id} has no audio URL and no Radio France transcript."
            )

        audio_path = config.paths.output_dir / (
            f"episode_{episode.source_id}{get_audio_file_suffix(episode.audio_url)}"
        )

        try:
            logging.info("Downloading audio file for episode %s.", episode.source_id)
            download_audio_file(
                episode.audio_url,
                audio_path,
                config.request_timeout_seconds,
            )
            transcription = _transcribe_audio(audio_path, config)
        finally:
            if audio_path.exists():
                audio_path.unlink()
                logging.info("Temporary audio file removed.")

    questions = _extract_questions(transcription, config)
    published_at_paris = episode.published_at.astimezone(PARIS_TIMEZONE)
    output_path = get_output_file_path_for_title(
        output_dir,
        episode.title,
        special_title_keywords=config.special_episodes.title_keywords,
        special_output_file_name=config.special_episodes.output_file,
    )

    append_episode_to_output(
        output_path,
        episode.title,
        published_at_paris,
        questions,
        source_id=episode.source_id,
    )
    logging.info(
        "Wrote %d questions for episode %s to %s.",
        len(questions),
        episode.source_id,
        output_path,
    )


def _transcribe_audio(audio_path: Path, config: AppConfig) -> str:
    if config.transcription_provider == "openai":
        if not config.openai_api_key:
            raise ValueError(
                "Missing OPENAI_API_KEY environment variable for OpenAI transcription."
            )

        openai_client = OpenAI(api_key=config.openai_api_key)
        logging.info(
            "Transcribing audio with OpenAI model %s.",
            config.openai_transcription_model,
        )
        return transcribe_audio_file_with_openai(
            audio_path,
            config.openai_transcription_model,
            openai_client,
        )

    if config.local_transcription.engine == "transcribe_cpp":
        logging.info(
            "Transcribing audio with local transcribe.cpp model %s.",
            config.local_transcription.primary_model,
        )
        result = transcribe_audio_file_with_transcribe_cpp(
            audio_path,
            config.local_transcription,
        )

        if result.used_fallback:
            logging.info("Local fallback model used: %s.", result.model_path)

        return result.text

    logging.info(
        "Transcribing audio with local Whisper model %s.",
        config.whisper_model,
    )
    return transcribe_audio_file(audio_path, config.whisper_model)


def _extract_questions(
    transcription: str,
    config: AppConfig,
) -> list[dict[str, Any]]:
    logging.info(
        "Extracting questions with OpenCode Go model %s.",
        config.opencode_model,
    )
    opencode_client = create_opencode_go_client(
        config.opencode_api_key,
        timeout_seconds=config.extraction_timeout_seconds,
    )
    extracted_data = extract_questions_and_answers(
        transcription,
        config.opencode_model,
        config.question_types,
        opencode_client,
    )
    questions = extracted_data.get("questions")

    if not isinstance(questions, list):
        raise ValueError("Extraction response does not contain a 'questions' list.")

    return questions


def _log_quota_status(quota: OpenApiQuotaGuard, label: str) -> None:
    status = quota.status()
    logging.info(
        "%s: %d/%d Radio France Open API calls used in the last 24 hours.",
        label,
        status.used,
        status.budget,
    )

    if status.resume_at is not None:
        logging.info(
            "Next Radio France Open API call allowed at %s.",
            status.resume_at.isoformat(),
        )
