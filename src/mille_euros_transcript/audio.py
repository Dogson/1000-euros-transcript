from __future__ import annotations

import importlib
import logging
import tempfile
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
DOWNLOAD_CHUNK_SIZE_BYTES = 1024 * 1024


def get_audio_file_suffix(audio_url: str) -> str:
    suffix = Path(urlparse(audio_url).path).suffix.lower()

    if suffix not in SUPPORTED_AUDIO_SUFFIXES:
        raise ValueError(f"Unsupported audio file extension in audio URL: {suffix or '(none)'}")

    return suffix


def download_audio_file(audio_url: str, output_path: Path, timeout_seconds: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        with requests.get(
            audio_url,
            timeout=timeout_seconds,
            stream=True,
        ) as response:
            response.raise_for_status()

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".part",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

                for chunk in response.iter_content(
                    chunk_size=DOWNLOAD_CHUNK_SIZE_BYTES,
                ):
                    if chunk:
                        temporary_file.write(chunk)

        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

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
