from __future__ import annotations

import importlib
import logging
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import LocalTranscriptionConfig
from .transcript_quality import find_transcript_issues

SAMPLE_RATE = 16000
ISSUE_OUTPUT_TRUNCATED = "output_truncated"

_log_callback_installed = False


@dataclass(frozen=True)
class EngineTranscript:
    text: str
    backend: str
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    model_path: Path
    backend: str
    audio_seconds: float
    elapsed_seconds: float
    used_fallback: bool
    primary_issues: tuple[str, ...]
    final_issues: tuple[str, ...]

    @property
    def realtime_factor(self) -> float:
        if self.elapsed_seconds <= 0:
            return 0.0

        return self.audio_seconds / self.elapsed_seconds


def decode_audio_to_pcm(
    audio_path: Path,
    *,
    ffmpeg_binary: str = "ffmpeg",
) -> Any:
    """Decode an audio file to 16 kHz mono float32 PCM using ffmpeg."""

    numpy = importlib.import_module("numpy")
    ffmpeg = shutil.which(ffmpeg_binary)

    if ffmpeg is None:
        raise RuntimeError(
            "ffmpeg was not found in PATH; it is required for local transcription."
        )

    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    completed = subprocess.run(command, capture_output=True, check=False)

    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg failed to decode {audio_path}: {detail or 'unknown error'}"
        )

    return numpy.frombuffer(completed.stdout, dtype="<f4").copy()


def _load_transcribe_cpp() -> Any:
    try:
        return importlib.import_module("transcribe_cpp")
    except ModuleNotFoundError as exc:
        if exc.name != "transcribe_cpp":
            raise

        raise RuntimeError(
            "Local transcription with transcribe.cpp requires the optional dependency. "
            'Install it with: python -m pip install -e ".[transcribe]"'
        ) from exc


class TranscribeCppEngine:
    """Thin wrapper around transcribe-cpp that keeps loaded models resident."""

    def __init__(self, backend: str = "auto") -> None:
        self._backend = backend
        self._module: Any | None = None
        self._models: dict[tuple[str, str], Any] = {}

    def _load_module(self) -> Any:
        global _log_callback_installed

        if self._module is None:
            module = _load_transcribe_cpp()

            if not _log_callback_installed:
                logger = logging.getLogger(__name__)

                def _handle_native_log(level: int, message: str) -> None:
                    # transcribe.cpp log levels: 1=info, 2=warn, 3=error, 4=debug.
                    if level == 3:
                        logger.error("transcribe.cpp: %s", message)
                    else:
                        logger.debug("transcribe.cpp: %s", message)

                module.set_log_callback(_handle_native_log)
                _log_callback_installed = True

            self._module = module

        return self._module

    def _get_model(self, model_path: Path) -> Any:
        module = self._load_module()
        path = Path(model_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Local transcription model not found: {path}. "
                "Download it with 'mille-euros-transcript download-models' or update "
                "local_transcription in config/config.json."
            )

        key = (str(path.resolve()), self._backend)
        model = self._models.get(key)

        if model is None:
            logging.info(
                "Loading local transcription model %s (backend=%s).",
                path,
                self._backend,
            )
            try:
                model = module.Model(str(path), backend=self._backend)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load local transcription model {path}: {exc}"
                ) from exc

            logging.info(
                "Loaded local transcription model %s (backend %s).",
                path,
                getattr(model, "backend", self._backend),
            )
            self._models[key] = model

        return model

    def transcribe_pcm(
        self,
        pcm: Any,
        model_path: Path,
        *,
        language: str | None = None,
        transcript_style: str | None = None,
    ) -> EngineTranscript:
        module = self._load_module()
        model = self._get_model(model_path)
        options: dict[str, Any] = {"timestamps": "none"}
        issues: list[str] = []

        if language:
            options["language"] = language

        if transcript_style:
            try:
                supports_style = bool(model.supports("transcript_style"))
            except Exception:
                supports_style = False

            if supports_style:
                options["transcript_style"] = transcript_style

        try:
            with model.session() as session:
                result = session.run(pcm, **options)
        except module.OutputTruncated as exc:
            partial = getattr(exc, "partial_result", None)

            if partial is None:
                raise

            logging.warning(
                "Transcription with %s hit the generation cap; keeping the partial transcript.",
                model_path,
            )
            result = partial
            issues.append(ISSUE_OUTPUT_TRUNCATED)

        text = str(getattr(result, "text", "") or "").strip()

        return EngineTranscript(
            text=text,
            backend=str(getattr(model, "backend", self._backend)),
            issues=tuple(issues),
        )

    def close(self) -> None:
        for model in self._models.values():
            close = getattr(model, "close", None)
            if close is not None:
                close()

        self._models.clear()


class LocalTranscriber:
    """Transcribe audio with the primary model and fall back on quality issues."""

    def __init__(
        self,
        config: LocalTranscriptionConfig,
        engine: TranscribeCppEngine | None = None,
    ) -> None:
        if config.engine != "transcribe_cpp":
            raise ValueError(
                "LocalTranscriber requires local_transcription.engine = 'transcribe_cpp'."
            )

        self.config = config
        self.engine = engine or TranscribeCppEngine(backend=config.backend)

    def transcribe_file(self, audio_path: Path) -> TranscriptionResult:
        return self.transcribe_pcm(decode_audio_to_pcm(audio_path))

    def transcribe_pcm(self, pcm: Any) -> TranscriptionResult:
        audio_seconds = len(pcm) / SAMPLE_RATE
        started = time.perf_counter()

        primary = self.engine.transcribe_pcm(
            pcm,
            self.config.primary_model,
            language=self.config.language,
            transcript_style=self.config.primary_transcript_style,
        )
        primary_issues = _collect_issues(primary.text, primary.issues)

        final_text = primary.text
        final_model = Path(self.config.primary_model)
        final_backend = primary.backend
        final_issues = primary_issues
        used_fallback = False
        fallback_model = self.config.fallback_model

        if (
            primary_issues
            and fallback_model is not None
            and Path(fallback_model) != final_model
        ):
            logging.warning(
                "Primary transcription quality check flagged %s for %s; "
                "retrying with fallback model %s.",
                ", ".join(primary_issues),
                final_model,
                fallback_model,
            )

            try:
                fallback = self.engine.transcribe_pcm(
                    pcm,
                    Path(fallback_model),
                    language=self.config.language,
                    transcript_style=self.config.fallback_transcript_style,
                )
            except Exception:
                logging.exception(
                    "Fallback transcription with %s failed; keeping the primary transcript.",
                    fallback_model,
                )
            else:
                fallback_issues = _collect_issues(fallback.text, fallback.issues)

                if fallback.text and (
                    not fallback_issues
                    or len(fallback_issues) < len(primary_issues)
                ):
                    logging.info(
                        "Fallback transcription accepted with %s.",
                        fallback_model,
                    )
                    final_text = fallback.text
                    final_model = Path(fallback_model)
                    final_backend = fallback.backend
                    final_issues = fallback_issues
                    used_fallback = True
                else:
                    logging.warning(
                        "Fallback transcription is still flagged (%s); "
                        "keeping the primary transcript.",
                        ", ".join(fallback_issues) or "empty",
                    )

        if not final_text:
            raise ValueError("Local transcription returned an empty transcription.")

        elapsed_seconds = time.perf_counter() - started

        return TranscriptionResult(
            text=final_text,
            model_path=final_model,
            backend=final_backend,
            audio_seconds=audio_seconds,
            elapsed_seconds=elapsed_seconds,
            used_fallback=used_fallback,
            primary_issues=primary_issues,
            final_issues=final_issues,
        )

    def close(self) -> None:
        self.engine.close()


def _collect_issues(text: str, extra_issues: tuple[str, ...]) -> tuple[str, ...]:
    issues = list(find_transcript_issues(text))

    for issue in extra_issues:
        if issue not in issues:
            issues.append(issue)

    return tuple(issues)


def transcribe_audio_file_with_transcribe_cpp(
    audio_path: Path,
    local_config: LocalTranscriptionConfig,
) -> TranscriptionResult:
    transcriber = LocalTranscriber(local_config)

    try:
        return transcriber.transcribe_file(audio_path)
    finally:
        transcriber.close()
