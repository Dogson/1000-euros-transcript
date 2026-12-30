from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import mille_euros_transcript.workflow as workflow
from mille_euros_transcript.config import (
    AppConfig,
    LocalTranscriptionConfig,
    RuntimePaths,
)
from mille_euros_transcript.openapi import CatalogEpisode
from mille_euros_transcript.quota import QuotaExceededError


PUBLISHED_AT = dt.datetime(2026, 7, 25, 12, 45, tzinfo=dt.timezone.utc)
SOURCE_ID = "11111111-1111-1111-1111-111111111111"


def _make_config(
    tmp_path: Path,
    provider: str = "openai",
    **overrides: Any,
) -> AppConfig:
    values: dict[str, Any] = {
        "opencode_api_key": "opencode-key",
        "openai_api_key": "openai-key" if provider == "openai" else None,
        "radiofrance_api_key": "radiofrance-key",
        "radiofrance_show_url": "https://example.com/show",
        "openapi_page_size": 25,
        "openapi_call_budget": 900,
        "transcription_provider": provider,
        "whisper_model": "base",
        "openai_transcription_model": "gpt-4o-transcribe",
        "opencode_model": "deepseek-v4.1-flash",
        "request_timeout_seconds": 60,
        "extraction_timeout_seconds": 300,
        "question_types": ["Bleu", "Blanche", "Rouge"],
        "paths": RuntimePaths(
            log_dir=tmp_path / "logs",
            output_dir=tmp_path / "output",
        ),
    }
    values.update(overrides)
    return AppConfig(**values)


def _make_episode(
    source_id: str = SOURCE_ID,
    *,
    published_at: dt.datetime = PUBLISHED_AT,
    title: str = "Episode location",
    audio_url: str | None = "https://example.com/episode.mp3",
) -> CatalogEpisode:
    return CatalogEpisode(
        source_id=source_id,
        diffusion_id=f"{source_id}_5",
        title=title,
        published_at=published_at,
        audio_url=audio_url,
    )


class FakeApiClient:
    def __init__(
        self,
        episodes: list[CatalogEpisode] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.episodes = list(episodes or [])
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def iter_episodes(self, show_url: str, page_size: int = 50):
        self.calls.append({"show_url": show_url, "page_size": page_size})
        yield from self.episodes
        if self.error is not None:
            raise self.error


def _install_fake_api(
    monkeypatch: pytest.MonkeyPatch,
    episodes: list[CatalogEpisode] | None = None,
    error: Exception | None = None,
) -> FakeApiClient:
    api_client = FakeApiClient(episodes, error)
    monkeypatch.setattr(
        workflow,
        "_build_api_client",
        lambda config, quota: api_client,
    )
    return api_client


def _patch_common_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    config: AppConfig,
) -> SimpleNamespace:
    openai_client = object()
    opencode_client = object()
    calls: dict[str, Any] = {
        "openai": [],
        "opencode": [],
        "extract": [],
        "transcripts": [],
    }

    def fake_openai(**kwargs: Any) -> object:
        calls["openai"].append(kwargs)
        return openai_client

    def fake_opencode_go_client(
        api_key: str,
        *,
        timeout_seconds: float | None = None,
    ) -> object:
        calls["opencode"].append(
            {"api_key": api_key, "timeout_seconds": timeout_seconds}
        )
        return opencode_client

    def fake_fetch_transcript(
        source_id: str,
        timeout_seconds: int,
    ) -> str | None:
        calls["transcripts"].append(
            {"source_id": source_id, "timeout_seconds": timeout_seconds}
        )
        return "Radio France transcription"

    def fake_extract(
        transcription: str,
        model: str,
        question_types: list[str],
        client: object,
    ) -> dict[str, Any]:
        calls["extract"].append(
            {
                "transcription": transcription,
                "model": model,
                "question_types": question_types,
                "client": client,
            }
        )
        return {
            "questions": [
                {"question": "Question?", "answer": "Answer.", "type": "Bleu"}
            ]
        }

    monkeypatch.setattr(workflow, "load_config", lambda config_path: config)
    monkeypatch.setattr(workflow, "configure_logging", lambda log_dir: None)
    monkeypatch.setattr(workflow, "OpenAI", fake_openai)
    monkeypatch.setattr(
        workflow,
        "create_opencode_go_client",
        fake_opencode_go_client,
    )
    monkeypatch.setattr(
        workflow,
        "fetch_radiofrance_transcript",
        fake_fetch_transcript,
    )
    monkeypatch.setattr(
        workflow,
        "extract_questions_and_answers",
        fake_extract,
    )

    return SimpleNamespace(
        openai=openai_client,
        opencode=opencode_client,
        calls=calls,
    )


def test_run_uses_radio_france_transcript_and_writes_output(
    tmp_path, monkeypatch
):
    config = _make_config(tmp_path)
    clients = _patch_common_dependencies(monkeypatch, config)
    api_client = _install_fake_api(
        monkeypatch,
        [
            _make_episode(
                published_at=dt.datetime(2026, 7, 24, 22, 30, tzinfo=dt.timezone.utc),
            )
        ],
    )

    def fail_download(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Audio must not be downloaded when a transcript is available.")

    def fail_openai(**kwargs: Any) -> object:
        pytest.fail("OpenAI must not be used when a transcript is available.")

    monkeypatch.setattr(workflow, "download_audio_file", fail_download)
    monkeypatch.setattr(workflow, "OpenAI", fail_openai)

    assert workflow.run(tmp_path / "config.json") == 1

    assert api_client.calls == [
        {"show_url": config.radiofrance_show_url, "page_size": 1}
    ]
    assert clients.calls["transcripts"] == [
        {"source_id": SOURCE_ID, "timeout_seconds": 60}
    ]
    assert clients.calls["openai"] == []
    assert clients.calls["opencode"] == [
        {"api_key": "opencode-key", "timeout_seconds": 300}
    ]
    assert clients.calls["extract"] == [
        {
            "transcription": "Radio France transcription",
            "model": "deepseek-v4.1-flash",
            "question_types": ["Bleu", "Blanche", "Rouge"],
            "client": clients.opencode,
        }
    ]
    output_path = config.paths.output_dir / "questions-reponses.json"
    assert json.loads(output_path.read_text(encoding="utf-8")) == {
        "episodes": [
            {
                "date": "2026-07-25",
                "source_id": SOURCE_ID,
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


def test_run_writes_special_episode_to_dedicated_output_file(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    _install_fake_api(
        monkeypatch,
        [_make_episode(title="à Monteux | spécial jeunes")],
    )

    assert workflow.run(tmp_path / "config.json") == 1

    generic_path = config.paths.output_dir / "questions-reponses.json"
    special_path = (
        config.paths.output_dir / "questions-reponses-special-jeunes.json"
    )
    assert not generic_path.exists()
    assert json.loads(special_path.read_text(encoding="utf-8")) == {
        "episodes": [
            {
                "date": "2026-07-25",
                "source_id": SOURCE_ID,
                "title": "à Monteux | spécial jeunes",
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


def test_run_skips_episode_already_present_in_special_output_file(
    tmp_path, monkeypatch
):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    _install_fake_api(
        monkeypatch,
        [_make_episode(title="à Monteux | spécial jeunes")],
    )
    special_path = (
        config.paths.output_dir / "questions-reponses-special-jeunes.json"
    )
    config.paths.output_dir.mkdir(parents=True)
    existing_content = json.dumps(
        {
            "episodes": [
                {
                    "date": "2026-07-25",
                    "source_id": SOURCE_ID,
                    "title": "à Monteux | spécial jeunes",
                    "questions": [],
                }
            ]
        }
    )
    special_path.write_text(existing_content, encoding="utf-8")
    monkeypatch.setattr(
        workflow,
        "fetch_radiofrance_transcript",
        lambda *args, **kwargs: pytest.fail("Transcript must not be fetched."),
    )

    assert workflow.run(tmp_path / "config.json") == 0

    assert not (config.paths.output_dir / "questions-reponses.json").exists()
    assert special_path.read_text(encoding="utf-8") == existing_content


def test_run_skips_episode_already_present_by_source_id(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    _install_fake_api(monkeypatch, [_make_episode()])
    output_path = config.paths.output_dir / "questions-reponses.json"
    config.paths.output_dir.mkdir(parents=True)
    existing_content = json.dumps(
        {
            "episodes": [
                {
                    "date": "2026-07-25",
                    "source_id": SOURCE_ID,
                    "title": "Existing",
                    "questions": [],
                }
            ]
        }
    )
    output_path.write_text(existing_content, encoding="utf-8")

    def fail_download(*args: Any, **kwargs: Any) -> None:
        pytest.fail("The audio must not be downloaded for a processed episode.")

    monkeypatch.setattr(workflow, "download_audio_file", fail_download)
    monkeypatch.setattr(
        workflow,
        "fetch_radiofrance_transcript",
        lambda *args, **kwargs: pytest.fail("Transcript must not be fetched."),
    )

    assert workflow.run(tmp_path / "config.json") == 0

    assert output_path.read_text(encoding="utf-8") == existing_content


def test_run_skips_legacy_episode_without_source_id_by_date(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    _install_fake_api(monkeypatch, [_make_episode()])
    output_path = config.paths.output_dir / "questions-reponses.json"
    config.paths.output_dir.mkdir(parents=True)
    existing_content = json.dumps(
        {
            "episodes": [
                {"date": "2026-07-25", "title": "Existing", "questions": []}
            ]
        }
    )
    output_path.write_text(existing_content, encoding="utf-8")
    monkeypatch.setattr(
        workflow,
        "fetch_radiofrance_transcript",
        lambda *args, **kwargs: pytest.fail("Transcript must not be fetched."),
    )

    assert workflow.run(tmp_path / "config.json") == 0

    assert output_path.read_text(encoding="utf-8") == existing_content


@pytest.mark.parametrize("provider", ["openai", "local"])
def test_run_falls_back_to_audio_and_uses_selected_provider(
    tmp_path,
    monkeypatch,
    provider,
):
    config = _make_config(tmp_path, provider)
    clients = _patch_common_dependencies(monkeypatch, config)
    _install_fake_api(monkeypatch, [_make_episode()])
    calls = {"openai": 0, "local": 0}

    monkeypatch.setattr(
        workflow,
        "fetch_radiofrance_transcript",
        lambda source_id, timeout_seconds: None,
    )

    def download(audio_url: str, output_path: Path, timeout_seconds: int) -> None:
        output_path.write_bytes(b"audio")

    def transcribe_local(audio_path: Path, model_name: str) -> str:
        calls["local"] += 1
        assert audio_path.exists()
        return "Local transcription"

    def transcribe_openai(
        audio_path: Path,
        model_name: str,
        client: object,
    ) -> str:
        calls["openai"] += 1
        assert client is clients.openai
        return "API transcription"

    monkeypatch.setattr(workflow, "download_audio_file", download)
    monkeypatch.setattr(workflow, "transcribe_audio_file", transcribe_local)
    monkeypatch.setattr(
        workflow,
        "transcribe_audio_file_with_openai",
        transcribe_openai,
    )

    assert workflow.run(tmp_path / "config.json") == 1

    assert calls[provider] == 1
    assert calls[{"openai": "local", "local": "openai"}[provider]] == 0
    expected_transcription = (
        "API transcription" if provider == "openai" else "Local transcription"
    )
    assert clients.calls["extract"][0]["transcription"] == expected_transcription
    expected_openai_calls = [{"api_key": "openai-key"}] if provider == "openai" else []
    assert clients.calls["openai"] == expected_openai_calls
    output_path = config.paths.output_dir / "questions-reponses.json"
    assert json.loads(output_path.read_text(encoding="utf-8")) == {
        "episodes": [
            {
                "date": "2026-07-25",
                "source_id": SOURCE_ID,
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
    assert not (config.paths.output_dir / f"episode_{SOURCE_ID}.mp3").exists()


def test_run_uses_local_transcribe_cpp_engine(tmp_path, monkeypatch):
    config = _make_config(
        tmp_path,
        "local",
        local_transcription=LocalTranscriptionConfig(engine="transcribe_cpp"),
    )
    _patch_common_dependencies(monkeypatch, config)
    _install_fake_api(monkeypatch, [_make_episode()])
    transcription_calls: list[LocalTranscriptionConfig] = []

    monkeypatch.setattr(
        workflow,
        "fetch_radiofrance_transcript",
        lambda source_id, timeout_seconds: None,
    )
    monkeypatch.setattr(
        workflow,
        "download_audio_file",
        lambda audio_url, output_path, timeout_seconds: output_path.write_bytes(b"audio"),
    )

    def fake_transcribe(audio_path: Path, local_config: LocalTranscriptionConfig):
        transcription_calls.append(local_config)
        return SimpleNamespace(
            text="Transcribed by transcribe.cpp",
            used_fallback=True,
            model_path=Path("fallback.gguf"),
        )

    def fail_whisper(*args: Any, **kwargs: Any) -> str:
        pytest.fail("Whisper must not be used when the transcribe_cpp engine is selected.")

    monkeypatch.setattr(
        workflow,
        "transcribe_audio_file_with_transcribe_cpp",
        fake_transcribe,
    )
    monkeypatch.setattr(workflow, "transcribe_audio_file", fail_whisper)

    assert workflow.run(tmp_path / "config.json") == 1

    assert transcription_calls == [config.local_transcription]
    output_path = config.paths.output_dir / "questions-reponses.json"
    assert json.loads(output_path.read_text(encoding="utf-8"))["episodes"][0][
        "source_id"
    ] == SOURCE_ID
    assert not (config.paths.output_dir / f"episode_{SOURCE_ID}.mp3").exists()


def test_run_returns_zero_when_no_episodes(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    _install_fake_api(monkeypatch, [])

    assert workflow.run(tmp_path / "config.json") == 0
    assert not (config.paths.output_dir / "questions-reponses.json").exists()


def test_run_skips_unavailable_episode(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    _install_fake_api(monkeypatch, [_make_episode(audio_url=None)])
    monkeypatch.setattr(
        workflow,
        "fetch_radiofrance_transcript",
        lambda source_id, timeout_seconds: None,
    )

    assert workflow.run(tmp_path / "config.json") == 0
    assert not (config.paths.output_dir / "questions-reponses.json").exists()


def test_run_cleans_audio_when_transcription_fails(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    _install_fake_api(monkeypatch, [_make_episode()])
    audio_path = config.paths.output_dir / f"episode_{SOURCE_ID}.mp3"

    monkeypatch.setattr(
        workflow,
        "fetch_radiofrance_transcript",
        lambda source_id, timeout_seconds: None,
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


def test_run_propagates_quota_error(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    resume_at = dt.datetime(2026, 7, 26, tzinfo=dt.timezone.utc)
    _install_fake_api(
        monkeypatch,
        error=QuotaExceededError("quota exhausted", resume_at=resume_at),
    )

    with pytest.raises(QuotaExceededError, match="quota exhausted"):
        workflow.run(tmp_path / "config.json")


def test_backfill_processes_newest_first_until_limit_and_skips_processed(
    tmp_path, monkeypatch
):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    episodes = [
        _make_episode(
            f"id-{index}",
            published_at=PUBLISHED_AT - dt.timedelta(days=index),
            title=f"Episode {index}",
        )
        for index in range(4)
    ]
    _install_fake_api(monkeypatch, episodes)
    output_path = config.paths.output_dir / "questions-reponses.json"
    config.paths.output_dir.mkdir(parents=True)
    output_path.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "date": "2026-07-24",
                        "source_id": "id-1",
                        "title": "Episode 1",
                        "questions": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    assert workflow.backfill(tmp_path / "config.json", limit=2) == 2

    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert [episode["source_id"] for episode in output["episodes"]] == [
        "id-1",
        "id-0",
        "id-2",
    ]
    assert [episode["title"] for episode in output["episodes"]] == [
        "Episode 1",
        "Episode 0",
        "Episode 2",
    ]
    assert output["episodes"][1]["date"] == "2026-07-25"
    assert output["episodes"][2]["date"] == "2026-07-23"


def test_backfill_routes_special_episodes_and_uses_both_output_files(
    tmp_path, monkeypatch
):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    episodes = [
        _make_episode(
            "id-old-special",
            published_at=PUBLISHED_AT,
            title="Ancien spécial jeunes",
        ),
        _make_episode(
            "id-new-special",
            published_at=PUBLISHED_AT - dt.timedelta(days=1),
            title="Nouveau spécial jeunes",
        ),
        _make_episode(
            "id-normal",
            published_at=PUBLISHED_AT - dt.timedelta(days=2),
            title="Episode normal",
        ),
    ]
    _install_fake_api(monkeypatch, episodes)
    config.paths.output_dir.mkdir(parents=True)
    special_path = (
        config.paths.output_dir / "questions-reponses-special-jeunes.json"
    )
    special_path.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "date": "2026-07-25",
                        "source_id": "id-old-special",
                        "title": "Ancien spécial jeunes",
                        "questions": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    assert workflow.backfill(tmp_path / "config.json", limit=5) == 2

    generic_output = json.loads(
        (config.paths.output_dir / "questions-reponses.json").read_text(
            encoding="utf-8"
        )
    )
    special_output = json.loads(special_path.read_text(encoding="utf-8"))
    assert [episode["source_id"] for episode in generic_output["episodes"]] == [
        "id-normal"
    ]
    assert [episode["source_id"] for episode in special_output["episodes"]] == [
        "id-old-special",
        "id-new-special",
    ]


def test_backfill_applies_date_filters_and_stops_at_lower_bound(
    tmp_path, monkeypatch
):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    episodes = [
        _make_episode(
            "id-new",
            published_at=dt.datetime(2026, 7, 25, 12, 0, tzinfo=dt.timezone.utc),
            title="Too new",
        ),
        _make_episode(
            "id-match",
            published_at=dt.datetime(2026, 7, 24, 12, 0, tzinfo=dt.timezone.utc),
            title="Match",
        ),
        _make_episode(
            "id-old",
            published_at=dt.datetime(2026, 7, 23, 12, 0, tzinfo=dt.timezone.utc),
            title="Too old",
        ),
    ]
    _install_fake_api(monkeypatch, episodes)

    processed = workflow.backfill(
        tmp_path / "config.json",
        limit=5,
        from_date=dt.date(2026, 7, 24),
        to_date=dt.date(2026, 7, 24),
    )

    assert processed == 1
    output_path = config.paths.output_dir / "questions-reponses.json"
    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert [episode["source_id"] for episode in output["episodes"]] == ["id-match"]


def test_backfill_dry_run_does_not_process(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    _install_fake_api(monkeypatch, [_make_episode()])

    monkeypatch.setattr(
        workflow,
        "fetch_radiofrance_transcript",
        lambda *args, **kwargs: pytest.fail("Dry-run must not fetch transcripts."),
    )
    monkeypatch.setattr(
        workflow,
        "create_opencode_go_client",
        lambda *args, **kwargs: pytest.fail("Dry-run must not create clients."),
    )

    assert workflow.backfill(tmp_path / "config.json", limit=1, dry_run=True) == 1
    assert not (config.paths.output_dir / "questions-reponses.json").exists()


def test_backfill_skips_unavailable_episode_and_continues(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    episodes = [
        _make_episode("id-missing", title="Missing", audio_url=None),
        _make_episode("id-ok", title="Available"),
    ]
    _install_fake_api(monkeypatch, episodes)

    def fake_transcript(source_id: str, timeout_seconds: int) -> str | None:
        return None if source_id == "id-missing" else "Transcription"

    monkeypatch.setattr(workflow, "fetch_radiofrance_transcript", fake_transcript)

    assert workflow.backfill(tmp_path / "config.json", limit=1) == 1
    output_path = config.paths.output_dir / "questions-reponses.json"
    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert [episode["source_id"] for episode in output["episodes"]] == ["id-ok"]


def test_backfill_stops_on_quota_error_after_saving_progress(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    _patch_common_dependencies(monkeypatch, config)
    _install_fake_api(
        monkeypatch,
        [_make_episode()],
        error=QuotaExceededError("quota exhausted"),
    )

    with pytest.raises(QuotaExceededError, match="quota exhausted"):
        workflow.backfill(tmp_path / "config.json", limit=5)

    output_path = config.paths.output_dir / "questions-reponses.json"
    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert [episode["source_id"] for episode in output["episodes"]] == [SOURCE_ID]


def test_get_quota_status_does_not_require_api_keys(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "openapi_call_budget": 750,
                "paths": {"output_dir": str(tmp_path / "output")},
            }
        ),
        encoding="utf-8",
    )

    status = workflow.get_quota_status(config_path)

    assert status.used == 0
    assert status.budget == 750
    assert status.remaining == 750
    assert status.resume_at is None


def test_backfill_rejects_invalid_arguments(tmp_path):
    with pytest.raises(ValueError, match="limit"):
        workflow.backfill(tmp_path / "config.json", limit=0)

    with pytest.raises(ValueError, match="from_date"):
        workflow.backfill(
            tmp_path / "config.json",
            limit=1,
            from_date=dt.date(2026, 7, 25),
            to_date=dt.date(2026, 7, 24),
        )
