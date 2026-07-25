from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

import mille_euros_transcript.audio as audio_module
from mille_euros_transcript.audio import (
    DOWNLOAD_CHUNK_SIZE_BYTES,
    download_audio_file,
    get_audio_file_suffix,
    transcribe_audio_file,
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


class FakeDownloadResponse:
    def __init__(
        self,
        chunks: list[bytes],
        stream_error: Exception | None = None,
    ) -> None:
        self.chunks = chunks
        self.stream_error = stream_error
        self.entered = False
        self.exited = False
        self.iter_content_chunk_size: int | None = None

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.exited = True

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int):
        self.iter_content_chunk_size = chunk_size

        for chunk in self.chunks:
            yield chunk

        if self.stream_error is not None:
            raise self.stream_error


def test_download_audio_file_streams_to_disk_and_closes_response(monkeypatch, tmp_path):
    response = FakeDownloadResponse([b"first", b"", b"second"])
    request_kwargs: dict[str, Any] = {}

    def fake_get(audio_url: str, **kwargs: Any) -> FakeDownloadResponse:
        request_kwargs.update(kwargs)
        return response

    monkeypatch.setattr(audio_module.requests, "get", fake_get)
    output_path = tmp_path / "episode.mp3"

    download_audio_file(
        "https://example.com/episode.mp3",
        output_path,
        timeout_seconds=60,
    )

    assert output_path.read_bytes() == b"firstsecond"
    assert request_kwargs == {"timeout": 60, "stream": True}
    assert response.iter_content_chunk_size == DOWNLOAD_CHUNK_SIZE_BYTES
    assert response.entered
    assert response.exited
    assert list(tmp_path.glob("*.part")) == []


def test_download_audio_file_removes_partial_file_on_stream_error(monkeypatch, tmp_path):
    response = FakeDownloadResponse(
        [b"partial"],
        stream_error=RuntimeError("Download interrupted"),
    )
    monkeypatch.setattr(audio_module.requests, "get", lambda *args, **kwargs: response)
    output_path = tmp_path / "episode.mp3"

    with pytest.raises(RuntimeError, match="Download interrupted"):
        download_audio_file(
            "https://example.com/episode.mp3",
            output_path,
            timeout_seconds=60,
        )

    assert response.exited
    assert not output_path.exists()
    assert list(tmp_path.iterdir()) == []


def test_get_audio_file_suffix_preserves_rss_media_format():
    audio_url = "https://example.com/episodes/latest.M4A?download=1"

    assert get_audio_file_suffix(audio_url) == ".m4a"


def test_get_audio_file_suffix_rejects_unsupported_format():
    with pytest.raises(ValueError, match="Unsupported audio file extension"):
        get_audio_file_suffix("https://example.com/episodes/latest.bin")


def test_audio_module_import_does_not_require_whisper():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "sys.modules['whisper'] = None; "
                "import mille_euros_transcript.audio"
            ),
        ],
        check=True,
    )


def test_transcribe_audio_file_loads_optional_whisper(monkeypatch, tmp_path):
    audio_path = tmp_path / "episode.mp3"
    audio_path.write_bytes(b"audio data")
    model = SimpleNamespace(transcribe=lambda path: {"text": f"Transcribed {path}"})
    whisper = SimpleNamespace(load_model=lambda model_name: model)
    monkeypatch.setattr(audio_module.importlib, "import_module", lambda name: whisper)

    transcription = transcribe_audio_file(audio_path, "base")

    assert transcription == f"Transcribed {audio_path}"


def test_transcribe_audio_file_explains_missing_local_extra(monkeypatch, tmp_path):
    def raise_missing_whisper(name):
        raise ModuleNotFoundError(
            "No module named 'whisper'",
            name="whisper",
        )

    monkeypatch.setattr(audio_module.importlib, "import_module", raise_missing_whisper)

    with pytest.raises(RuntimeError, match=r"\.\[local\]"):
        transcribe_audio_file(tmp_path / "episode.mp3", "base")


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
