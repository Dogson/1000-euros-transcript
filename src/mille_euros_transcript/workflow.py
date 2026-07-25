from __future__ import annotations

import logging
from pathlib import Path

from openai import OpenAI

from .audio import (
    download_audio_file,
    get_audio_file_suffix,
    transcribe_audio_file,
    transcribe_audio_file_with_openai,
)
from .config import DEFAULT_CONFIG_PATH, load_config
from .extraction import extract_questions_and_answers
from .logging_config import configure_logging
from .notion import (
    create_notion_client,
    get_entry_date,
    get_latest_database_entry,
    send_questions_to_notion,
)
from .rss import get_entry_audio_url, get_entry_published_at, get_latest_entry, load_feed


def run(config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    config = load_config(config_path)
    configure_logging(config.paths.log_dir)
    config.paths.output_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Configuration loaded from %s.", config_path)

    notion_client = create_notion_client(config.notion_token)
    openai_client = OpenAI(api_key=config.openai_api_key)
    latest_notion_entry = get_latest_database_entry(
        notion_client,
        config.notion_data_source_id,
        config.notion_properties,
    )
    latest_notion_date = (
        get_entry_date(latest_notion_entry, config.notion_properties)
        if latest_notion_entry is not None
        else None
    )

    logging.info("Loading RSS feed from %s.", config.rss_url)
    latest_rss_entry = get_latest_entry(load_feed(config.rss_url))
    feed_published_at = get_entry_published_at(latest_rss_entry)

    if latest_notion_date == feed_published_at.date():
        logging.info("Latest RSS entry is already present in Notion.")
        return

    audio_url = get_entry_audio_url(latest_rss_entry)
    audio_path = config.paths.output_dir / f"latest_episode{get_audio_file_suffix(audio_url)}"

    try:
        logging.info("Downloading audio file.")
        download_audio_file(
            audio_url,
            audio_path,
            config.request_timeout_seconds,
        )

        if config.transcription_provider == "openai":
            logging.info(
                "Transcribing audio with OpenAI model %s.",
                config.openai_transcription_model,
            )
            transcription = transcribe_audio_file_with_openai(
                audio_path,
                config.openai_transcription_model,
                openai_client,
            )
        else:
            logging.info(
                "Transcribing audio with local Whisper model %s.",
                config.whisper_model,
            )
            transcription = transcribe_audio_file(audio_path, config.whisper_model)

        logging.info("Extracting questions with OpenAI model %s.", config.openai_model)
        extracted_data = extract_questions_and_answers(
            transcription,
            config.openai_model,
            config.question_types,
            openai_client,
        )

        logging.info("Sending extracted questions to Notion.")
        send_questions_to_notion(
            notion_client,
            config.notion_data_source_id,
            extracted_data,
            str(latest_rss_entry.title),
            feed_published_at,
            config.notion_properties,
        )
    finally:
        if audio_path.exists():
            audio_path.unlink()
            logging.info("Temporary audio file removed.")
