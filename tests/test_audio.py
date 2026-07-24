from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from mille_euros_transcript.audio import (
    get_audio_file_suffix,
    transcribe_audio_file_with_openai,
)


class FakeTranscriptions:
    def __init__(self, text: str) -> None:
        self.text = text
        self.create_kwargs: dict[str, Any] | None = None
        self.audio_bytes: bytes | None = None

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.create_kwargs = kwargs
        self.audio_bytes = kwargs["file"].read()
        return SimpleNamespace(text=self.text)


class FakeOpenAIClient:
    def __init__(self, text: str) -> None:
        self.transcriptions = FakeTranscriptions(text)
        self.audio = SimpleNamespace(transcriptions=self.transcriptions)


def test_get_audio_file_suffix_preserves_rss_media_format():
    audio_url = "https://example.com/episodes/latest.M4A?download=1"

    assert get_audio_file_suffix(audio_url) == ".m4a"


def test_get_audio_file_suffix_rejects_unsupported_format():
    with pytest.raises(ValueError, match="Unsupported audio file extension"):
        get_audio_file_suffix("https://example.com/episodes/latest.bin")


def test_transcribe_audio_file_with_openai(tmp_path):
    audio_path = tmp_path / "episode.mp3"
    audio_path.write_bytes(b"audio data")
    client = FakeOpenAIClient(" Bonjour à tous. ")

    transcription = transcribe_audio_file_with_openai(
        audio_path,
        "gpt-4o-transcribe",
        client,
    )

    assert transcription == " Bonjour à tous. "
    assert client.transcriptions.create_kwargs is not None
    assert client.transcriptions.create_kwargs["model"] == "gpt-4o-transcribe"
    assert client.transcriptions.create_kwargs["language"] == "fr"
    assert client.transcriptions.create_kwargs["chunking_strategy"] == "auto"
    assert client.transcriptions.audio_bytes == b"audio data"


def test_transcribe_audio_file_with_openai_rejects_empty_response(tmp_path):
    audio_path = tmp_path / "episode.mp3"
    audio_path.write_bytes(b"audio data")

    with pytest.raises(ValueError, match="empty transcription"):
        transcribe_audio_file_with_openai(
            audio_path,
            "gpt-4o-transcribe",
            FakeOpenAIClient("  "),
        )
