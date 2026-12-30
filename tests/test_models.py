from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import mille_euros_transcript.models as models
from mille_euros_transcript.models import (
    MODEL_SPECS,
    ModelSpec,
    download_model,
    get_model_spec,
)


class FakeDownloadResponse:
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.entered = False
        self.exited = False
        self.raise_for_status_called = False

    def __enter__(self) -> "FakeDownloadResponse":
        self.entered = True
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.exited = True

    def raise_for_status(self) -> None:
        self.raise_for_status_called = True

    def iter_content(self, chunk_size: int):
        for chunk in self.chunks:
            yield chunk


def test_get_model_spec_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown model name"):
        get_model_spec("unknown-model")


def test_download_model_streams_to_disk_and_skips_existing(monkeypatch, tmp_path):
    payload = b"model-bytes"
    monkeypatch.setitem(
        MODEL_SPECS,
        "test-model",
        ModelSpec(
            name="test-model",
            repo_id="example/test-model",
            filename="test-model.gguf",
            size_bytes=len(payload),
        ),
    )
    response = FakeDownloadResponse([b"model", b"", b"-bytes"])
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_get(url: str, **kwargs: Any) -> FakeDownloadResponse:
        calls.append((url, kwargs))
        return response

    monkeypatch.setattr(models.requests, "get", fake_get)
    dest_dir = tmp_path / "models"

    path = download_model("test-model", dest_dir, timeout_seconds=30)

    assert path == dest_dir / "test-model.gguf"
    assert path.read_bytes() == payload
    assert calls == [
        (
            "https://huggingface.co/example/test-model/resolve/main/test-model.gguf",
            {"stream": True, "timeout": 30},
        )
    ]
    assert response.entered and response.exited
    assert response.raise_for_status_called
    assert list(dest_dir.glob("*.part")) == []

    monkeypatch.setattr(
        models.requests,
        "get",
        lambda *args, **kwargs: pytest.fail("The model must not be downloaded twice."),
    )
    assert download_model("test-model", dest_dir) == path


def test_download_model_rejects_wrong_size(monkeypatch, tmp_path):
    monkeypatch.setitem(
        MODEL_SPECS,
        "test-model",
        ModelSpec(
            name="test-model",
            repo_id="example/test-model",
            filename="test-model.gguf",
            size_bytes=100,
        ),
    )
    monkeypatch.setattr(
        models.requests,
        "get",
        lambda url, **kwargs: FakeDownloadResponse([b"short"]),
    )
    dest_dir = tmp_path / "models"

    with pytest.raises(ValueError, match="expected 100 bytes"):
        download_model("test-model", dest_dir)

    assert list(dest_dir.iterdir()) == []


def test_download_model_force_redownloads_existing_file(monkeypatch, tmp_path):
    payload = b"fresh"
    monkeypatch.setitem(
        MODEL_SPECS,
        "test-model",
        ModelSpec(
            name="test-model",
            repo_id="example/test-model",
            filename="test-model.gguf",
            size_bytes=len(payload),
        ),
    )
    target_dir = tmp_path / "models"
    target_dir.mkdir()
    (target_dir / "test-model.gguf").write_bytes(b"stale")
    monkeypatch.setattr(
        models.requests,
        "get",
        lambda url, **kwargs: FakeDownloadResponse([payload]),
    )

    path = download_model("test-model", target_dir, force=True)

    assert path.read_bytes() == payload


def test_model_registry_contains_recommended_models():
    assert "cohere-transcribe-2.0-nano" in MODEL_SPECS
    assert "cohere-transcribe-2.0" in MODEL_SPECS
    assert "parakeet-ultra" in MODEL_SPECS
    assert Path(get_model_spec("cohere-transcribe-2.0-nano").filename).suffix == ".gguf"
