from __future__ import annotations

import datetime as dt
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import mille_euros_transcript.workflow as workflow
from mille_euros_transcript.config import (
    AppConfig,
    NotionProperties,
    RuntimePaths,
)


PUBLISHED_AT = dt.datetime(2026, 7, 25, 12, 45, tzinfo=dt.timezone.utc)


def _make_config(tmp_path: Path, provider: str = "openai") -> AppConfig:
    return AppConfig(
        rss_url="https://example.com/rss.xml",
        notion_token="notion-token",
        openai_api_key="openai-key",
        notion_data_source_id="data-source-id",
        transcription_provider=provider,
        whisper_model="base",
        openai_transcription_model="gpt-4o-transcribe",
        openai_model="gpt-4o-mini",
        request_timeout_seconds=60,
        question_types=["Bleu", "Blanche", "Rouge"],
        paths=RuntimePaths(
            log_dir=tmp_path / "logs",
            output_dir=tmp_path / "out",
        ),
        notion_properties=NotionProperties(),
    )


def _patch_common_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    config: AppConfig,
) -> tuple[object, object]:
    notion_client = object()
    openai_client = object()
    entry = SimpleNamespace(title="Episode location")

    monkeypatch.setattr(workflow, "load_config", lambda config_path: config)
    monkeypatch.setattr(workflow, "configure_logging", lambda log_dir: None)
    monkeypatch.setattr(
        workflow,
        "create_notion_client",
        lambda notion_token: notion_client,
    )
    monkeypatch.setattr(
        workflow,
        "OpenAI",
        lambda api_key: openai_client,
    )
    monkeypatch.setattr(workflow, "load_feed", lambda rss_url: object())
    monkeypatch.setattr(workflow, "get_latest_entry", lambda feed: entry)
    monkeypatch.setattr(
        workflow,
        "get_entry_published_at",
        lambda rss_entry: PUBLISHED_AT,
    )

    return notion_client, openai_client


def test_run_skips_episode_already_present_for_the_day(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    notion_client, _ = _patch_common_dependencies(monkeypatch, config)
    existing_entry = object()

    monkeypatch.setattr(
        workflow,
        "get_latest_database_entry",
        lambda client, data_source_id, properties: existing_entry,
    )
    monkeypatch.setattr(
        workflow,
        "get_entry_date",
        lambda entry, properties: PUBLISHED_AT.date(),
    )

    def fail_download(*args: Any, **kwargs: Any) -> None:
        pytest.fail("The audio must not be downloaded for an already processed day.")

    monkeypatch.setattr(workflow, "download_audio_file", fail_download)

    workflow.run(tmp_path / "config.json")

    assert notion_client is not None
    assert config.paths.output_dir.is_dir()


@pytest.mark.parametrize("provider", ["openai", "local"])
def test_run_uses_selected_transcription_provider_and_cleans_audio(
    tmp_path,
    monkeypatch,
    provider,
):
    config = _make_config(tmp_path, provider)
    notion_client, openai_client = _patch_common_dependencies(monkeypatch, config)
    calls = {"openai": 0, "local": 0}
    sent_payload: dict[str, Any] = {}

    monkeypatch.setattr(
        workflow,
        "get_latest_database_entry",
        lambda client, data_source_id, properties: None,
    )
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

    def send(
        client: object,
        data_source_id: str,
        extracted_data: dict[str, Any],
        location: str,
        published_at: dt.datetime,
        properties: NotionProperties,
    ) -> None:
        sent_payload.update(extracted_data)
        assert client is notion_client
        assert location == "Episode location"

    monkeypatch.setattr(workflow, "download_audio_file", download)
    monkeypatch.setattr(workflow, "transcribe_audio_file", transcribe_local)
    monkeypatch.setattr(
        workflow,
        "transcribe_audio_file_with_openai",
        transcribe_openai,
    )
    monkeypatch.setattr(workflow, "extract_questions_and_answers", extract)
    monkeypatch.setattr(workflow, "send_questions_to_notion", send)

    workflow.run(tmp_path / "config.json")

    assert calls[provider] == 1
    assert calls[{"openai": "local", "local": "openai"}[provider]] == 0
    assert sent_payload["questions"][0]["question"] == "Question?"
    assert not (config.paths.output_dir / "latest_episode.mp3").exists()


def test_run_cleans_audio_when_transcription_fails(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    audio_path = config.paths.output_dir / "latest_episode.mp3"

    monkeypatch.setattr(
        workflow,
        "get_latest_database_entry",
        lambda client, data_source_id, properties: None,
    )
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
