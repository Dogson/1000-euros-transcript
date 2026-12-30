from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import mille_euros_transcript.workflow as workflow
from mille_euros_transcript.config import AppConfig, RuntimePaths


PUBLISHED_AT = dt.datetime(2026, 7, 25, 12, 45, tzinfo=dt.timezone.utc)


def _make_config(tmp_path: Path, provider: str = "openai") -> AppConfig:
    return AppConfig(
        rss_url="https://example.com/rss.xml",
        openai_api_key="openai-key",
        transcription_provider=provider,
        whisper_model="base",
        openai_transcription_model="gpt-4o-transcribe",
        openai_model="gpt-4o-mini",
        request_timeout_seconds=60,
        question_types=["Bleu", "Blanche", "Rouge"],
        paths=RuntimePaths(
            log_dir=tmp_path / "logs",
            output_dir=tmp_path / "output",
        ),
    )


def _patch_common_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    config: AppConfig,
) -> object:
    openai_client = object()
    entry = SimpleNamespace(title="Episode location")

    monkeypatch.setattr(workflow, "load_config", lambda config_path: config)
    monkeypatch.setattr(workflow, "configure_logging", lambda log_dir: None)
    monkeypatch.setattr(workflow, "OpenAI", lambda api_key: openai_client)
    monkeypatch.setattr(workflow, "load_feed", lambda rss_url: object())
    monkeypatch.setattr(workflow, "get_latest_entry", lambda feed: entry)
    monkeypatch.setattr(
        workflow,
        "get_entry_published_at",
        lambda rss_entry: PUBLISHED_AT,
    )

    return openai_client


def test_run_skips_episode_already_present_in_output_file(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    output_path = config.paths.output_dir / "questions-reponses.json"
    config.paths.output_dir.mkdir(parents=True)
    existing_content = json.dumps(
        {"episodes": [{"date": "2026-07-25", "title": "Existing", "questions": []}]}
    )
    output_path.write_text(existing_content, encoding="utf-8")

    def fail_download(*args: Any, **kwargs: Any) -> None:
        pytest.fail("The audio must not be downloaded for an already processed episode.")

    monkeypatch.setattr(workflow, "download_audio_file", fail_download)

    workflow.run(tmp_path / "config.json")

    assert output_path.read_text(encoding="utf-8") == existing_content
    assert config.paths.output_dir.is_dir()


@pytest.mark.parametrize("provider", ["openai", "local"])
def test_run_uses_selected_transcription_provider_and_writes_output(
    tmp_path,
    monkeypatch,
    provider,
):
    config = _make_config(tmp_path, provider)
    openai_client = _patch_common_dependencies(monkeypatch, config)
    calls = {"openai": 0, "local": 0}

    monkeypatch.setattr(
        workflow,
        "get_entry_audio_url",
        lambda entry: "https://example.com/episode.mp3",
    )

    def download(audio_url: str, output_path: Path, timeout_seconds: int) -> None:
        output_path.write_bytes(b"audio")

    def transcribe_local(audio_path: Path, model_name: str) -> str:
        calls["local"] += 1
        return "Local transcription"

    def transcribe_openai(
        audio_path: Path,
        model_name: str,
        client: object,
    ) -> str:
        calls["openai"] += 1
        assert client is openai_client
        return "API transcription"

    def extract(
        transcription: str,
        model: str,
        question_types: list[str],
        client: object,
    ) -> dict[str, Any]:
        assert client is openai_client
        return {
            "questions": [
                {"question": "Question?", "answer": "Answer.", "type": "Bleu"}
            ]
        }

    monkeypatch.setattr(workflow, "download_audio_file", download)
    monkeypatch.setattr(workflow, "transcribe_audio_file", transcribe_local)
    monkeypatch.setattr(
        workflow,
        "transcribe_audio_file_with_openai",
        transcribe_openai,
    )
    monkeypatch.setattr(workflow, "extract_questions_and_answers", extract)

    workflow.run(tmp_path / "config.json")

    assert calls[provider] == 1
    assert calls[{"openai": "local", "local": "openai"}[provider]] == 0
    output_path = config.paths.output_dir / "questions-reponses.json"
    assert json.loads(output_path.read_text(encoding="utf-8")) == {
        "episodes": [
            {
                "date": "2026-07-25",
                "title": "Episode location",
                "questions": [
                    {
                        "question": "Question?",
                        "answer": "Answer.",
                        "type": "Bleu",
                    }
                ],
            }
        ]
    }
    assert not (config.paths.output_dir / "latest_episode.mp3").exists()


def test_run_cleans_audio_when_transcription_fails(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    audio_path = config.paths.output_dir / "latest_episode.mp3"

    monkeypatch.setattr(
        workflow,
        "get_entry_audio_url",
        lambda entry: "https://example.com/episode.mp3",
    )
    monkeypatch.setattr(
        workflow,
        "download_audio_file",
        lambda audio_url, output_path, timeout_seconds: output_path.write_bytes(b"audio"),
    )

    def fail_transcription(
        audio_path: Path,
        model_name: str,
        client: object,
    ) -> str:
        raise RuntimeError("Transcription failed")

    monkeypatch.setattr(
        workflow,
        "transcribe_audio_file_with_openai",
        fail_transcription,
    )

    with pytest.raises(RuntimeError, match="Transcription failed"):
        workflow.run(tmp_path / "config.json")

    assert not audio_path.exists()
    assert not (config.paths.output_dir / "questions-reponses.json").exists()
