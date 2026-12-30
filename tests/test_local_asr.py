from __future__ import annotations

import shutil
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import mille_euros_transcript.local_asr as local_asr
from mille_euros_transcript.config import LocalTranscriptionConfig
from mille_euros_transcript.local_asr import (
    ISSUE_OUTPUT_TRUNCATED,
    EngineTranscript,
    LocalTranscriber,
    TranscribeCppEngine,
    decode_audio_to_pcm,
)
from mille_euros_transcript.transcript_quality import ISSUE_ENGLISH_DRIFT, ISSUE_TOO_SHORT

FRENCH_TEXT = (
    "Bonjour à tous et bienvenue dans le jeu des mille euros. Les candidats sont "
    "réunis dans la salle des fêtes de la commune et le public est très nombreux."
)
ENGLISH_TEXT = (
    "Welcome to the show and thank you for listening. Today we are going to talk "
    "about the game and you will hear what the candidates have to say about it."
)


class FakeEngine:
    def __init__(self, responses: dict[str, list[Any]]) -> None:
        self.responses = {key: list(value) for key, value in responses.items()}
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def transcribe_pcm(
        self,
        pcm: Any,
        model_path: Path,
        *,
        language: str | None = None,
        transcript_style: str | None = None,
    ) -> EngineTranscript:
        self.calls.append(
            {
                "model_path": Path(model_path),
                "language": language,
                "transcript_style": transcript_style,
            }
        )
        outcome = self.responses[str(model_path)].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def close(self) -> None:
        self.closed = True


def _config(**overrides: Any) -> LocalTranscriptionConfig:
    values: dict[str, Any] = {
        "engine": "transcribe_cpp",
        "primary_model": Path("primary.gguf"),
        "fallback_model": Path("fallback.gguf"),
        "language": "fr",
        "backend": "vulkan",
        "primary_transcript_style": "clean",
        "fallback_transcript_style": "clean",
    }
    values.update(overrides)
    return LocalTranscriptionConfig(**values)


def test_local_transcriber_requires_transcribe_cpp_engine():
    with pytest.raises(ValueError, match="transcribe_cpp"):
        LocalTranscriber(_config(engine="whisper"))


def test_clean_primary_transcript_does_not_use_fallback():
    engine = FakeEngine({"primary.gguf": [EngineTranscript(FRENCH_TEXT, "Vulkan0")]})
    transcriber = LocalTranscriber(_config(), engine=engine)

    result = transcriber.transcribe_pcm([0.0] * 16000)

    assert result.text == FRENCH_TEXT
    assert result.used_fallback is False
    assert result.model_path == Path("primary.gguf")
    assert result.backend == "Vulkan0"
    assert result.audio_seconds == 1.0
    assert result.primary_issues == ()
    assert result.final_issues == ()
    assert len(engine.calls) == 1
    assert engine.calls[0] == {
        "model_path": Path("primary.gguf"),
        "language": "fr",
        "transcript_style": "clean",
    }


def test_flagged_primary_transcript_uses_clean_fallback():
    engine = FakeEngine(
        {
            "primary.gguf": [EngineTranscript(ENGLISH_TEXT, "Vulkan0")],
            "fallback.gguf": [EngineTranscript(FRENCH_TEXT, "CPU")],
        }
    )
    transcriber = LocalTranscriber(_config(), engine=engine)

    result = transcriber.transcribe_pcm([0.0] * 16000)

    assert result.text == FRENCH_TEXT
    assert result.used_fallback is True
    assert result.model_path == Path("fallback.gguf")
    assert result.backend == "CPU"
    assert result.primary_issues == (ISSUE_ENGLISH_DRIFT,)
    assert result.final_issues == ()
    assert [call["model_path"] for call in engine.calls] == [
        Path("primary.gguf"),
        Path("fallback.gguf"),
    ]


def test_keeps_primary_when_fallback_is_still_flagged():
    engine = FakeEngine(
        {
            "primary.gguf": [EngineTranscript(ENGLISH_TEXT, "Vulkan0")],
            "fallback.gguf": [EngineTranscript(ENGLISH_TEXT, "Vulkan0")],
        }
    )
    transcriber = LocalTranscriber(_config(), engine=engine)

    result = transcriber.transcribe_pcm([0.0] * 16000)

    assert result.text == ENGLISH_TEXT
    assert result.used_fallback is False
    assert result.primary_issues == (ISSUE_ENGLISH_DRIFT,)
    assert result.final_issues == (ISSUE_ENGLISH_DRIFT,)


def test_keeps_primary_when_fallback_raises():
    engine = FakeEngine(
        {
            "primary.gguf": [EngineTranscript("Bonjour à tous.", "Vulkan0")],
            "fallback.gguf": [RuntimeError("fallback failed")],
        }
    )
    transcriber = LocalTranscriber(_config(), engine=engine)

    result = transcriber.transcribe_pcm([0.0] * 16000)

    assert result.text == "Bonjour à tous."
    assert result.used_fallback is False
    assert result.primary_issues == (ISSUE_TOO_SHORT,)
    assert result.model_path == Path("primary.gguf")


def test_engine_truncation_issue_triggers_fallback():
    engine = FakeEngine(
        {
            "primary.gguf": [
                EngineTranscript(FRENCH_TEXT, "Vulkan0", (ISSUE_OUTPUT_TRUNCATED,))
            ],
            "fallback.gguf": [EngineTranscript(FRENCH_TEXT, "Vulkan0")],
        }
    )
    transcriber = LocalTranscriber(_config(), engine=engine)

    result = transcriber.transcribe_pcm([0.0] * 16000)

    assert result.used_fallback is True
    assert result.primary_issues == (ISSUE_OUTPUT_TRUNCATED,)
    assert result.final_issues == ()


def test_fallback_disabled_keeps_primary_issues():
    engine = FakeEngine({"primary.gguf": [EngineTranscript(ENGLISH_TEXT, "Vulkan0")]})
    transcriber = LocalTranscriber(_config(fallback_model=None), engine=engine)

    result = transcriber.transcribe_pcm([0.0] * 16000)

    assert result.text == ENGLISH_TEXT
    assert result.used_fallback is False
    assert len(engine.calls) == 1


def test_empty_primary_without_fallback_raises():
    engine = FakeEngine({"primary.gguf": [EngineTranscript("", "Vulkan0")]})
    transcriber = LocalTranscriber(_config(fallback_model=None), engine=engine)

    with pytest.raises(ValueError, match="empty transcription"):
        transcriber.transcribe_pcm([0.0] * 16000)


def test_decode_audio_to_pcm_requires_ffmpeg(monkeypatch, tmp_path):
    monkeypatch.setattr(local_asr.shutil, "which", lambda name: None)

    with pytest.raises(RuntimeError, match="ffmpeg"):
        decode_audio_to_pcm(tmp_path / "episode.mp3")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_decode_audio_to_pcm_resamples_to_16k_mono(tmp_path):
    audio_path = tmp_path / "tone.wav"

    with wave.open(str(audio_path), "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(8000)
        frames = b"".join(
            struct.pack("<hh", 1000, -1000) for _ in range(4000)
        )
        wav_file.writeframes(frames)

    pcm = decode_audio_to_pcm(audio_path)

    assert len(pcm) == 8000
    assert str(pcm.dtype) == "float32"


class FakeOutputTruncated(RuntimeError):
    def __init__(self, partial_result: Any) -> None:
        super().__init__("output truncated")
        self.partial_result = partial_result


class FakeSession:
    def __init__(self, model: "FakeModel") -> None:
        self.model = model

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        return None

    def run(self, pcm: Any, **options: Any) -> SimpleNamespace:
        self.model.run_calls.append(options)
        outcome = self.model.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeModel:
    def __init__(self, module: Any, path: str, backend: str) -> None:
        self.module = module
        self.path = path
        self.backend = "Vulkan0"
        self.arch = "cohere_v2"
        self.supports_style = True
        self.outcomes: list[Any] = []
        self.run_calls: list[dict[str, Any]] = []
        self.closed = False

    def supports(self, feature: str) -> bool:
        assert feature == "transcript_style"
        return self.supports_style

    def session(self) -> FakeSession:
        return FakeSession(self)

    def close(self) -> None:
        self.closed = True


class FakeModule:
    OutputTruncated = FakeOutputTruncated

    def __init__(self) -> None:
        self.models: list[FakeModel] = []
        self.log_callback: Any = None

    def set_log_callback(self, handler: Any) -> None:
        self.log_callback = handler

    def Model(self, path: str, *, backend: str = "auto") -> FakeModel:
        raise AssertionError("The model factory must be patched by the test.")


@pytest.fixture
def fake_module(monkeypatch) -> FakeModule:
    module = FakeModule()
    monkeypatch.setattr(local_asr, "_log_callback_installed", False)
    monkeypatch.setattr(
        local_asr.importlib, "import_module", lambda name: module
    )
    return module


def _make_model_file(tmp_path: Path) -> Path:
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"fake model")
    return model_path


def test_transcribe_cpp_engine_loads_model_once_and_passes_options(
    fake_module, tmp_path
):
    model_path = _make_model_file(tmp_path)
    engine = TranscribeCppEngine(backend="vulkan")

    def fake_model_factory(path: str, *, backend: str = "auto") -> FakeModel:
        model = FakeModel(fake_module, path, backend)
        model.outcomes.extend(
            [
                SimpleNamespace(text="  Bonjour  "),
                SimpleNamespace(text="  Bonjour  "),
            ]
        )
        model.supports_style = False
        fake_module.models.append(model)
        return model

    fake_module.Model = fake_model_factory  # type: ignore[method-assign]

    first = engine.transcribe_pcm(
        [0.0],
        model_path,
        language="fr",
        transcript_style="clean",
    )
    second = engine.transcribe_pcm([0.0], model_path, language=None)

    assert first == EngineTranscript(text="Bonjour", backend="Vulkan0")
    assert second.text == "Bonjour"
    assert len(fake_module.models) == 1
    model = fake_module.models[0]
    assert model.run_calls == [
        {"timestamps": "none", "language": "fr"},
        {"timestamps": "none"},
    ]
    assert fake_module.log_callback is not None

    engine.close()
    assert model.closed is True


def test_transcribe_cpp_engine_passes_style_when_supported(fake_module, tmp_path):
    model_path = _make_model_file(tmp_path)
    engine = TranscribeCppEngine(backend="auto")

    def fake_model_factory(path: str, *, backend: str = "auto") -> FakeModel:
        model = FakeModel(fake_module, path, backend)
        model.outcomes.append(SimpleNamespace(text="Texte propre"))
        fake_module.models.append(model)
        return model

    fake_module.Model = fake_model_factory  # type: ignore[method-assign]

    result = engine.transcribe_pcm(
        [0.0],
        model_path,
        language="fr",
        transcript_style="clean",
    )

    assert result.text == "Texte propre"
    assert fake_module.models[0].run_calls == [
        {
            "timestamps": "none",
            "language": "fr",
            "transcript_style": "clean",
        }
    ]


def test_transcribe_cpp_engine_recovers_partial_transcript_on_truncation(
    fake_module, tmp_path
):
    model_path = _make_model_file(tmp_path)
    engine = TranscribeCppEngine()

    def fake_model_factory(path: str, *, backend: str = "auto") -> FakeModel:
        model = FakeModel(fake_module, path, backend)
        model.outcomes.append(
            FakeOutputTruncated(SimpleNamespace(text="Texte partiel"))
        )
        fake_module.models.append(model)
        return model

    fake_module.Model = fake_model_factory  # type: ignore[method-assign]

    result = engine.transcribe_pcm([0.0], model_path)

    assert result.text == "Texte partiel"
    assert result.issues == (ISSUE_OUTPUT_TRUNCATED,)


def test_transcribe_cpp_engine_reports_missing_model_file(tmp_path):
    engine = TranscribeCppEngine()
    engine._module = FakeModule()

    with pytest.raises(FileNotFoundError, match="download-models"):
        engine.transcribe_pcm([0.0], tmp_path / "missing.gguf")


def test_transcribe_cpp_engine_explains_missing_extra(monkeypatch):
    def raise_missing(name: str) -> Any:
        raise ModuleNotFoundError("No module named 'transcribe_cpp'", name=name)

    monkeypatch.setattr(local_asr, "_log_callback_installed", False)
    monkeypatch.setattr(local_asr.importlib, "import_module", raise_missing)
    engine = TranscribeCppEngine()

    with pytest.raises(RuntimeError, match=r"\.\[transcribe\]"):
        engine._load_module()
