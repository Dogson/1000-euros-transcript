from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import mille_euros_transcript.batch as batch
import mille_euros_transcript.extraction as extraction_module
from mille_euros_transcript.batch import (
    STATUS_EXTRACTED,
    STATUS_EXTRACT_FAILED,
    STATUS_PENDING,
    STATUS_TRANSCRIBE_FAILED,
    STATUS_TRANSCRIBED,
    BatchState,
    Episode,
    export_batch_output,
    load_episode_manifest,
    run_batch,
)
from mille_euros_transcript.config import (
    AppConfig,
    LocalTranscriptionConfig,
    RuntimePaths,
    SpecialEpisodesConfig,
)
from mille_euros_transcript.local_asr import TranscriptionResult

FRENCH_A = (
    "Bonjour à tous et bienvenue dans le jeu des mille euros. Les candidats sont "
    "réunis dans la salle des fêtes et le public est très nombreux aujourd'hui."
)
FRENCH_B = (
    "Nous sommes réunis à Cagny dans le Calvados pour une nouvelle émission. "
    "Le maire de la commune est présent et les candidats répondent aux questions."
)


def _make_config(
    tmp_path: Path,
    *,
    engine: str = "transcribe_cpp",
    special_episodes: SpecialEpisodesConfig | None = None,
) -> AppConfig:
    return AppConfig(
        opencode_api_key="opencode-key",
        openai_api_key=None,
        transcription_provider="local",
        whisper_model="base",
        openai_transcription_model="gpt-4o-transcribe",
        opencode_model="deepseek-v4.1-flash",
        request_timeout_seconds=30,
        extraction_timeout_seconds=300,
        question_types=["Bleu", "Blanche", "Rouge"],
        paths=RuntimePaths(log_dir=tmp_path / "logs", output_dir=tmp_path / "output"),
        local_transcription=LocalTranscriptionConfig(
            engine=engine,
            primary_model=tmp_path / "primary.gguf",
            fallback_model=tmp_path / "fallback.gguf",
        ),
        special_episodes=special_episodes or SpecialEpisodesConfig(),
    )


def _write_manifest(tmp_path: Path, episodes: list[dict[str, Any]]) -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"episodes": episodes}), encoding="utf-8")
    return path


def _install_fake_io(
    monkeypatch: pytest.MonkeyPatch,
    texts: dict[str, str],
    *,
    fallback: frozenset[str] = frozenset(),
    failures: dict[str, int] | None = None,
) -> type:
    remaining_failures = dict(failures or {})

    def fake_download(audio_url: str, output_path: Path, timeout_seconds: int) -> None:
        output_path.write_bytes(audio_url.encode("utf-8"))

    def fake_decode(audio_path: Path) -> bytes:
        return audio_path.read_bytes()

    class FakeTranscriber:
        instances: list["FakeTranscriber"] = []

        def __init__(self, config: LocalTranscriptionConfig) -> None:
            self.config = config
            self.closed = False
            FakeTranscriber.instances.append(self)

        def transcribe_pcm(self, pcm: bytes) -> TranscriptionResult:
            audio_url = pcm.decode("utf-8")
            if remaining_failures.get(audio_url, 0) > 0:
                remaining_failures[audio_url] -= 1
                raise RuntimeError(f"transcription failed for {audio_url}")

            used_fallback = audio_url in fallback

            return TranscriptionResult(
                text=texts[audio_url],
                model_path=Path("fallback.gguf") if used_fallback else Path("primary.gguf"),
                backend="Vulkan0",
                audio_seconds=10.0,
                elapsed_seconds=1.0,
                used_fallback=used_fallback,
                primary_issues=("english_drift",) if used_fallback else (),
                final_issues=(),
            )

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(batch, "download_audio_file", fake_download)
    monkeypatch.setattr(batch, "decode_audio_to_pcm", fake_decode)
    monkeypatch.setattr(batch, "LocalTranscriber", FakeTranscriber)
    return FakeTranscriber


def _install_fake_extraction(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_extract(
        transcription: str,
        model: str,
        question_types: list[str],
        client: Any,
    ) -> dict[str, Any]:
        calls.append(
            {
                "transcription": transcription,
                "model": model,
                "question_types": question_types,
                "client": client,
            }
        )
        return {
            "questions": [
                {
                    "question": f"Question about {transcription[:12]}",
                    "answer": "Réponse",
                    "type": "Bleu",
                }
            ]
        }

    monkeypatch.setattr(
        extraction_module, "extract_questions_and_answers", fake_extract
    )
    return calls


def test_load_episode_manifest_supports_json_object_and_normalizes_dates(tmp_path):
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "audio_url": " https://example.com/a.mp3 ",
                "title": " Episode A ",
                "date": "2026-01-02",
            },
            {
                "id": "episode-b",
                "audio_url": "https://example.com/b.mp3",
                "title": "Episode B",
                "published": "Wed, 30 Dec 2026 12:45:20 +0100",
            },
        ],
    )

    episodes = load_episode_manifest(manifest)

    assert len(episodes) == 2
    assert episodes[0].audio_url == "https://example.com/a.mp3"
    assert episodes[0].title == "Episode A"
    assert episodes[0].date == "2026-01-02"
    assert len(episodes[0].id) == 16
    assert episodes[1] == Episode(
        id="episode-b",
        audio_url="https://example.com/b.mp3",
        title="Episode B",
        date="2026-12-30",
    )


def test_load_episode_manifest_supports_jsonl(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n".join(
            [
                json.dumps({"id": "a", "audio_url": "https://example.com/a.mp3"}),
                "",
                json.dumps(
                    {
                        "id": "b",
                        "audio_url": "https://example.com/b.mp3",
                        "published_at": "2025-06-01T10:00:00Z",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    episodes = load_episode_manifest(manifest)

    assert [episode.id for episode in episodes] == ["a", "b"]
    assert episodes[1].date == "2025-06-01"
    assert episodes[0].date is None


@pytest.mark.parametrize(
    "content, message",
    [
        ("[]", "does not contain any episodes"),
        (json.dumps([{"title": "No URL"}]), "audio_url"),
        (
            json.dumps(
                [
                    {"id": "a", "audio_url": "https://example.com/a.mp3"},
                    {"id": "a", "audio_url": "https://example.com/b.mp3"},
                ]
            ),
            "Duplicate episode id",
        ),
        ("{not json", "Invalid JSON"),
        (json.dumps({"title": "missing episodes"}), "'episodes' list"),
    ],
)
def test_load_episode_manifest_rejects_invalid_input(tmp_path, content, message):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_episode_manifest(manifest)


def test_batch_state_tracks_transitions_and_attempts(tmp_path):
    state = BatchState(tmp_path / "state.sqlite3")

    assert (
        state.import_episodes(
            [
                Episode("a", "https://example.com/a.mp3", "Episode A", "2026-01-01"),
                Episode("b", "https://example.com/b.mp3", "Episode B", None),
            ]
        )
        == 2
    )
    assert state.import_episodes([Episode("a", "https://example.com/a.mp3", "A", None)]) == 0

    pending = state.list_for_transcription(max_attempts=2)
    assert {row["id"] for row in pending} == {"a", "b"}
    assert state.get_episode("a")["status"] == STATUS_PENDING

    state.begin_transcription("a")
    result = TranscriptionResult(
        text=FRENCH_A,
        model_path=Path("fallback.gguf"),
        backend="Vulkan0",
        audio_seconds=12.0,
        elapsed_seconds=0.25,
        used_fallback=True,
        primary_issues=("english_drift",),
        final_issues=(),
    )
    state.mark_transcribed("a", result)

    row_a = state.get_episode("a")
    assert row_a is not None
    assert row_a["status"] == STATUS_TRANSCRIBED
    assert row_a["transcript"] == FRENCH_A
    assert row_a["transcribe_attempts"] == 1
    assert row_a["used_fallback"] == 1
    assert row_a["transcription_backend"] == "Vulkan0"
    assert json.loads(row_a["primary_issues"]) == ["english_drift"]
    assert [row["id"] for row in state.list_for_transcription(max_attempts=2)] == ["b"]

    assert [row["id"] for row in state.list_for_extraction(max_attempts=2)] == ["a"]
    state.begin_extraction("a")
    state.mark_extraction_failed("a", "rate limit")
    assert state.get_episode("a")["extract_attempts"] == 1
    assert [row["id"] for row in state.list_for_extraction(max_attempts=2)] == ["a"]

    state.begin_extraction("a")
    state.mark_extracted("a", [{"question": "Q", "answer": "A", "type": "Bleu"}])
    row_a = state.get_episode("a")
    assert row_a["status"] == STATUS_EXTRACTED
    assert json.loads(row_a["questions_json"]) == [
        {"question": "Q", "answer": "A", "type": "Bleu"}
    ]
    assert state.list_for_extraction(max_attempts=2) == []

    state.begin_transcription("b")
    state.begin_transcription("b")
    state.mark_transcription_failed("b", "network error")
    assert state.list_for_transcription(max_attempts=2) == []
    assert [row["id"] for row in state.list_for_transcription(max_attempts=3)] == ["b"]
    assert state.status_counts() == {STATUS_EXTRACTED: 1, STATUS_TRANSCRIBE_FAILED: 1}
    failures = state.list_failures()
    assert [failure["id"] for failure in failures] == ["b"]
    assert failures[0]["last_error"] == "network error"


def test_run_batch_transcribes_extracts_and_exports(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "id": "ep-b",
                "audio_url": "https://example.com/b.mp3",
                "title": "Episode B",
                "date": "2026-01-02",
            },
            {
                "id": "ep-a",
                "audio_url": "https://example.com/a.mp3",
                "title": "Episode A",
                "date": "2026-01-01",
            },
        ],
    )
    transcriber = _install_fake_io(
        monkeypatch,
        {
            "https://example.com/a.mp3": FRENCH_A,
            "https://example.com/b.mp3": FRENCH_B,
        },
    )
    extraction_client = object()
    monkeypatch.setattr(batch, "_create_opencode_go_client", lambda cfg: extraction_client)
    extraction_calls = _install_fake_extraction(monkeypatch)
    state_path = tmp_path / "state.sqlite3"
    output_path = tmp_path / "output" / "questions-reponses.json"

    summary = run_batch(
        config,
        manifest,
        state_path=state_path,
        export_path=output_path,
        download_workers=2,
        extract_workers=2,
        max_attempts=2,
    )

    assert summary.imported == 2
    assert summary.transcribed == 2
    assert summary.extracted == 2
    assert summary.fallback_transcriptions == 0
    assert summary.failed_transcriptions == 0
    assert summary.failed_extractions == 0
    assert summary.status_counts == {STATUS_EXTRACTED: 2}
    assert len(transcriber.instances) == 1
    assert transcriber.instances[0].closed is True
    assert transcriber.instances[0].config is config.local_transcription
    assert len(extraction_calls) == 2
    assert {call["model"] for call in extraction_calls} == {config.opencode_model}
    assert {call["client"] for call in extraction_calls} == {extraction_client}

    data = json.loads(output_path.read_text(encoding="utf-8"))
    assert data == {
        "episodes": [
            {
                "date": "2026-01-01",
                "title": "Episode A",
                "questions": [
                    {
                        "question": f"Question about {FRENCH_A[:12]}",
                        "answer": "Réponse",
                        "type": "Bleu",
                    }
                ],
            },
            {
                "date": "2026-01-02",
                "title": "Episode B",
                "questions": [
                    {
                        "question": f"Question about {FRENCH_B[:12]}",
                        "answer": "Réponse",
                        "type": "Bleu",
                    }
                ],
            },
        ]
    }


def test_run_batch_records_fallback_transcriptions(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    manifest = _write_manifest(
        tmp_path,
        [{"id": "ep-a", "audio_url": "https://example.com/a.mp3", "date": "2026-01-01"}],
    )
    _install_fake_io(
        monkeypatch,
        {"https://example.com/a.mp3": FRENCH_A},
        fallback=frozenset({"https://example.com/a.mp3"}),
    )
    monkeypatch.setattr(batch, "_create_opencode_go_client", lambda cfg: object())
    _install_fake_extraction(monkeypatch)
    state_path = tmp_path / "state.sqlite3"

    summary = run_batch(
        config,
        manifest,
        state_path=state_path,
        skip_extraction=False,
        max_attempts=2,
    )

    assert summary.transcribed == 1
    assert summary.fallback_transcriptions == 1
    assert summary.extracted == 1
    row = BatchState(state_path).get_episode("ep-a")
    assert row is not None
    assert row["used_fallback"] == 1
    assert row["transcription_model"] == "fallback.gguf"
    assert json.loads(row["primary_issues"]) == ["english_drift"]


def test_run_batch_retries_transcription_failures(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    manifest = _write_manifest(
        tmp_path,
        [
            {"id": "ep-a", "audio_url": "https://example.com/a.mp3", "date": "2026-01-01"},
            {"id": "ep-b", "audio_url": "https://example.com/b.mp3", "date": "2026-01-02"},
        ],
    )
    _install_fake_io(
        monkeypatch,
        {
            "https://example.com/a.mp3": FRENCH_A,
            "https://example.com/b.mp3": FRENCH_B,
        },
        failures={"https://example.com/a.mp3": 1, "https://example.com/b.mp3": 10},
    )
    monkeypatch.setattr(batch, "_create_opencode_go_client", lambda cfg: object())
    _install_fake_extraction(monkeypatch)
    state_path = tmp_path / "state.sqlite3"

    summary = run_batch(
        config,
        manifest,
        state_path=state_path,
        download_workers=1,
        extract_workers=1,
        max_attempts=2,
    )

    assert summary.transcribed == 1
    assert summary.extracted == 1
    assert summary.failed_transcriptions == 1
    state = BatchState(state_path)
    row_a = state.get_episode("ep-a")
    row_b = state.get_episode("ep-b")
    assert row_a is not None and row_b is not None
    assert row_a["status"] == STATUS_EXTRACTED
    assert row_a["transcribe_attempts"] == 2
    assert row_b["status"] == STATUS_TRANSCRIBE_FAILED
    assert row_b["transcribe_attempts"] == 2
    assert "transcription failed" in row_b["last_error"]


def test_run_batch_retries_extraction_failures(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    manifest = _write_manifest(
        tmp_path,
        [{"id": "ep-a", "audio_url": "https://example.com/a.mp3", "date": "2026-01-01"}],
    )
    _install_fake_io(monkeypatch, {"https://example.com/a.mp3": FRENCH_A})
    monkeypatch.setattr(batch, "_create_opencode_go_client", lambda cfg: object())
    attempts = {"count": 0}

    def flaky_extract(
        transcription: str,
        model: str,
        question_types: list[str],
        client: Any,
    ) -> dict[str, Any]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("rate limited")
        return {"questions": []}

    monkeypatch.setattr(
        extraction_module, "extract_questions_and_answers", flaky_extract
    )
    state_path = tmp_path / "state.sqlite3"

    summary = run_batch(
        config,
        manifest,
        state_path=state_path,
        skip_extraction=False,
        max_attempts=2,
    )

    assert attempts["count"] == 2
    assert summary.transcribed == 1
    assert summary.extracted == 1
    assert summary.failed_extractions == 0
    row = BatchState(state_path).get_episode("ep-a")
    assert row is not None
    assert row["status"] == STATUS_EXTRACTED
    assert row["extract_attempts"] == 2


def test_run_batch_can_skip_extraction_and_extract_later(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    manifest = _write_manifest(
        tmp_path,
        [{"id": "ep-a", "audio_url": "https://example.com/a.mp3", "date": "2026-01-01"}],
    )
    transcriber = _install_fake_io(
        monkeypatch, {"https://example.com/a.mp3": FRENCH_A}
    )
    monkeypatch.setattr(
        batch,
        "_create_opencode_go_client",
        lambda cfg: pytest.fail(
            "OpenCode Go must not be called when extraction is skipped."
        ),
    )
    state_path = tmp_path / "state.sqlite3"

    first = run_batch(
        config,
        manifest,
        state_path=state_path,
        skip_extraction=True,
    )

    assert first.transcribed == 1
    assert first.extracted == 0
    assert first.status_counts == {STATUS_TRANSCRIBED: 1}
    state = BatchState(state_path)
    row = state.get_episode("ep-a")
    assert row is not None
    assert row["transcript"] == FRENCH_A

    monkeypatch.setattr(batch, "_create_opencode_go_client", lambda cfg: object())
    _install_fake_extraction(monkeypatch)
    output_path = tmp_path / "output" / "questions-reponses.json"

    second = run_batch(
        config,
        manifest,
        state_path=state_path,
        skip_extraction=False,
        export_path=output_path,
    )

    assert second.transcribed == 0
    assert second.extracted == 1
    assert second.status_counts == {STATUS_EXTRACTED: 1}
    assert len(transcriber.instances) == 1
    assert output_path.exists()


def test_run_batch_requires_transcribe_cpp_engine(tmp_path):
    config = _make_config(tmp_path, engine="whisper")
    manifest = _write_manifest(
        tmp_path,
        [{"id": "ep-a", "audio_url": "https://example.com/a.mp3"}],
    )

    with pytest.raises(ValueError, match="transcribe_cpp"):
        run_batch(config, manifest, state_path=tmp_path / "state.sqlite3")


def test_run_batch_limit_processes_first_manifest_entries_only(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    manifest = _write_manifest(
        tmp_path,
        [
            {"id": "ep-a", "audio_url": "https://example.com/a.mp3", "date": "2026-01-01"},
            {"id": "ep-b", "audio_url": "https://example.com/b.mp3", "date": "2026-01-02"},
        ],
    )
    _install_fake_io(
        monkeypatch,
        {
            "https://example.com/a.mp3": FRENCH_A,
            "https://example.com/b.mp3": FRENCH_B,
        },
    )
    state_path = tmp_path / "state.sqlite3"

    summary = run_batch(
        config,
        manifest,
        state_path=state_path,
        limit=1,
        skip_extraction=True,
    )

    assert summary.imported == 1
    assert summary.transcribed == 1
    state = BatchState(state_path)
    assert state.get_episode("ep-a") is not None
    assert state.get_episode("ep-b") is None


def test_run_batch_routes_special_episodes_using_config(tmp_path, monkeypatch):
    config = _make_config(
        tmp_path,
        special_episodes=SpecialEpisodesConfig(
            title_keywords=("ados",),
            output_file="questions-reponses-ados.json",
        ),
    )
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "id": "ep-special",
                "audio_url": "https://example.com/a.mp3",
                "title": "Spécial ADOS",
                "date": "2026-01-01",
            }
        ],
    )
    _install_fake_io(monkeypatch, {"https://example.com/a.mp3": FRENCH_A})
    monkeypatch.setattr(batch, "_create_opencode_go_client", lambda cfg: object())
    _install_fake_extraction(monkeypatch)
    output_path = tmp_path / "output" / "questions-reponses.json"

    summary = run_batch(
        config,
        manifest,
        state_path=tmp_path / "state.sqlite3",
        export_path=output_path,
        max_attempts=2,
    )

    assert summary.extracted == 1
    assert json.loads(output_path.read_text(encoding="utf-8")) == {"episodes": []}
    special_path = tmp_path / "output" / "questions-reponses-ados.json"
    data = json.loads(special_path.read_text(encoding="utf-8"))
    assert [episode["title"] for episode in data["episodes"]] == ["Spécial ADOS"]


def test_export_batch_output_routes_special_episodes_to_dedicated_file(tmp_path):
    state = BatchState(tmp_path / "state.sqlite3")
    state.import_episodes(
        [
            Episode(
                "ep-special",
                "https://example.com/special.mp3",
                "à Monteux | spécial jeunes",
                "2026-01-02",
            ),
            Episode(
                "ep-normal",
                "https://example.com/normal.mp3",
                "Episode normal",
                "2026-01-01",
            ),
        ]
    )

    for episode_id, question in [
        ("ep-special", "Special question"),
        ("ep-normal", "Normal question"),
    ]:
        state.begin_extraction(episode_id)
        state.mark_extracted(
            episode_id,
            [{"question": question, "answer": "Answer", "type": "Bleu"}],
        )

    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True)
    generic_path = output_dir / "questions-reponses.json"
    generic_path.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "date": "2025-12-31",
                        "title": "Ancien spécial jeunes",
                        "questions": [{"question": "Old", "answer": "O", "type": "Bleu"}],
                    },
                    {
                        "date": "2025-12-30",
                        "title": "Existing generic",
                        "questions": [],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    exported = export_batch_output(state, generic_path)

    assert exported == 2
    generic_data = json.loads(generic_path.read_text(encoding="utf-8"))
    special_path = output_dir / "questions-reponses-special-jeunes.json"
    special_data = json.loads(special_path.read_text(encoding="utf-8"))
    assert [episode["title"] for episode in generic_data["episodes"]] == [
        "Existing generic",
        "Episode normal",
    ]
    assert [episode["title"] for episode in special_data["episodes"]] == [
        "Ancien spécial jeunes",
        "à Monteux | spécial jeunes",
    ]


def test_export_batch_output_merges_with_existing_episodes(tmp_path):
    state = BatchState(tmp_path / "state.sqlite3")
    state.import_episodes(
        [
            Episode("ep-a", "https://example.com/a.mp3", "Episode A", "2026-01-01"),
            Episode("ep-b", "https://example.com/b.mp3", "", None),
        ]
    )

    for episode_id, questions in [
        ("ep-a", [{"question": "New A", "answer": "A", "type": "Bleu"}]),
        ("ep-b", [{"question": "B", "answer": "B", "type": "Rouge"}]),
    ]:
        state.begin_extraction(episode_id)
        state.mark_extracted(episode_id, questions)

    output_path = tmp_path / "output" / "questions-reponses.json"
    output_path.parent.mkdir(parents=True)
    output_path.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "date": "2026-01-01",
                        "title": "Episode A",
                        "questions": [{"question": "Old A", "answer": "A", "type": "Bleu"}],
                    },
                    {
                        "date": "2025-12-31",
                        "title": "Existing",
                        "questions": [{"question": "E", "answer": "E", "type": "Bleu"}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    exported = export_batch_output(state, output_path)

    assert exported == 2
    data = json.loads(output_path.read_text(encoding="utf-8"))
    episodes = data["episodes"]
    assert [episode["title"] for episode in episodes] == ["Existing", "Episode A", "ep-b"]
    assert episodes[1]["questions"] == [
        {"question": "New A", "answer": "A", "type": "Bleu"}
    ]
    assert episodes[2] == {
        "date": "",
        "title": "ep-b",
        "questions": [{"question": "B", "answer": "B", "type": "Rouge"}],
    }
