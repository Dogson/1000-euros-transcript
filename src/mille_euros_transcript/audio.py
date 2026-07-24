from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from openai import OpenAI


SUPPORTED_AUDIO_SUFFIXES = {
    ".flac",
    ".m4a",
    ".mp3",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".ogg",
    ".wav",
    ".webm",
}


def get_audio_file_suffix(audio_url: str) -> str:
    suffix = Path(urlparse(audio_url).path).suffix.lower()

    if suffix not in SUPPORTED_AUDIO_SUFFIXES:
        raise ValueError(f"Unsupported audio file extension in RSS URL: {suffix or '(none)'}")

    return suffix


def download_audio_file(audio_url: str, output_path: Path, timeout_seconds: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(audio_url, timeout=timeout_seconds)
    response.raise_for_status()

    output_path.write_bytes(response.content)
    logging.info("Audio file downloaded to %s.", output_path)


def transcribe_audio_file(audio_path: Path, model_name: str) -> str:
    whisper = _load_whisper()
    model = whisper.load_model(model_name)
    result = model.transcribe(str(audio_path))
    transcription = result.get("text")

    if not isinstance(transcription, str) or not transcription.strip():
        raise ValueError("Whisper returned an empty transcription.")

    logging.info("Audio transcription completed.")

    return transcription


def _load_whisper() -> Any:
    try:
        return importlib.import_module("whisper")
    except ModuleNotFoundError as exc:
        if exc.name != "whisper":
            raise

        raise RuntimeError(
            "Local Whisper transcription requires the optional dependency. "
            'Install it with: python -m pip install -e ".[local]"'
        ) from exc


def transcribe_audio_file_with_openai(
    audio_path: Path,
    model_name: str,
    client: Any | None = None,
) -> str:
    openai_client = client or OpenAI()

    with audio_path.open("rb") as audio_file:
        result = openai_client.audio.transcriptions.create(
            model=model_name,
            file=audio_file,
            language="fr",
            chunking_strategy="auto",
        )

    transcription = getattr(result, "text", None)

    if not isinstance(transcription, str) or not transcription.strip():
        raise ValueError("OpenAI returned an empty transcription.")

    logging.info(
        "Audio transcription completed with the OpenAI API (%s characters).",
        len(transcription),
    )

    return transcription
