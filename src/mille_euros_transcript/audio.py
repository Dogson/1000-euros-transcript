from __future__ import annotations

import logging
from pathlib import Path

import requests
import whisper


def download_audio_file(audio_url: str, output_path: Path, timeout_seconds: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(audio_url, timeout=timeout_seconds)
    response.raise_for_status()

    output_path.write_bytes(response.content)
    logging.info("Audio file downloaded to %s.", output_path)


def transcribe_audio_file(audio_path: Path, model_name: str) -> str:
    model = whisper.load_model(model_name)
    result = model.transcribe(str(audio_path))
    transcription = result.get("text")

    if not isinstance(transcription, str) or not transcription.strip():
        raise ValueError("Whisper returned an empty transcription.")

    logging.info("Audio transcription completed.")

    return transcription
