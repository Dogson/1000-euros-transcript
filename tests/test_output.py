from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

import mille_euros_transcript.output as output_module
from mille_euros_transcript.output import (
    append_episode_to_output,
    get_output_file_path,
    get_output_file_path_for_title,
    get_processed_episode_keys,
    get_special_output_file_path,
    has_episode_for_date,
    has_episode_for_source_id,
    is_special_episode,
    load_output_data,
    write_output_data,
)


PUBLISHED_AT = dt.datetime(2026, 7, 25, 12, 45, tzinfo=dt.timezone.utc)


def test_get_output_file_path_uses_questions_reponses_file_name(tmp_path):
    assert get_output_file_path(tmp_path) == tmp_path / "questions-reponses.json"


def test_get_special_output_file_path_uses_configured_file_name(tmp_path):
    assert get_special_output_file_path(tmp_path) == (
        tmp_path / "questions-reponses-special-jeunes.json"
    )
    assert get_special_output_file_path(tmp_path, "custom.json") == (
        tmp_path / "custom.json"
    )


@pytest.mark.parametrize(
    "title",
    [
        "à Monteux | spécial jeunes",
        "Spécial JEUNES",
        "Emission spéciale Jeunes",
        '"jeunes',
        'spécial "jeunes"',
        "à Paris | spécial enfants",
        "Spécial ENFANTS",
        'spécial "enfants"',
    ],
)
def test_is_special_episode_matches_default_keywords(title):
    assert is_special_episode(title)


@pytest.mark.parametrize(
    "title",
    [
        "Episode location",
        "Spécial jeunesse",
        "Spécial jeune",
        '"jeune',
        "Enfance",
        "Un enfant",
        "",
    ],
)
def test_is_special_episode_ignores_other_titles(title):
    assert not is_special_episode(title)


def test_is_special_episode_matches_configured_keywords_without_accents():
    assert is_special_episode("Emission SPECIAL", "spécial")
    assert is_special_episode("Emission SPECIAL", ["spécial", "ados"])


def test_get_output_file_path_for_title_routes_to_matching_file(tmp_path):
    assert get_output_file_path_for_title(
        tmp_path,
        "à Monteux | spécial jeunes",
    ) == tmp_path / "questions-reponses-special-jeunes.json"
    assert get_output_file_path_for_title(
        tmp_path,
        "à Paris | spécial enfants",
    ) == tmp_path / "questions-reponses-special-jeunes.json"
    assert get_output_file_path_for_title(
        tmp_path,
        "Episode location",
    ) == tmp_path / "questions-reponses.json"
    assert get_output_file_path_for_title(
        tmp_path,
        "à Monteux | spécial jeunes",
        special_title_keywords=["ados"],
        special_output_file_name="custom.json",
    ) == tmp_path / "questions-reponses.json"
    assert get_output_file_path_for_title(
        tmp_path,
        "Emission pour ADOS",
        special_title_keywords=["ados"],
        special_output_file_name="custom.json",
    ) == tmp_path / "custom.json"


def test_load_output_data_defaults_to_empty_episodes(tmp_path):
    assert load_output_data(tmp_path / "questions-reponses.json") == {"episodes": []}


def test_append_episode_to_output_creates_file(tmp_path):
    output_path = tmp_path / "output" / "questions-reponses.json"

    append_episode_to_output(
        output_path,
        "Episode title",
        PUBLISHED_AT,
        [{"question": "Question ?", "answer": "Réponse.", "type": "Repêchage"}],
    )

    content = output_path.read_text(encoding="utf-8")

    assert content.endswith("\n")
    assert "Repêchage" in content
    assert json.loads(content) == {
        "episodes": [
            {
                "date": "2026-07-25",
                "title": "Episode title",
                "questions": [
                    {
                        "question": "Question ?",
                        "answer": "Réponse.",
                        "type": "Repêchage",
                    }
                ],
            }
        ]
    }


def test_append_episode_to_output_preserves_existing_episodes(tmp_path):
    output_path = tmp_path / "questions-reponses.json"

    append_episode_to_output(
        output_path,
        "First episode",
        dt.datetime(2026, 7, 24, tzinfo=dt.timezone.utc),
        [{"question": "First?", "answer": "First.", "type": "Bleu"}],
    )
    append_episode_to_output(
        output_path,
        "Second episode",
        PUBLISHED_AT,
        [{"question": "Second?", "answer": "Second.", "type": "Rouge"}],
    )

    episodes = load_output_data(output_path)["episodes"]

    assert [episode["title"] for episode in episodes] == [
        "First episode",
        "Second episode",
    ]
    assert [episode["date"] for episode in episodes] == ["2026-07-24", "2026-07-25"]


def test_has_episode_for_date_detects_existing_date(tmp_path):
    output_path = tmp_path / "questions-reponses.json"
    append_episode_to_output(output_path, "Episode title", PUBLISHED_AT, [])

    assert has_episode_for_date(output_path, dt.date(2026, 7, 25))
    assert not has_episode_for_date(output_path, dt.date(2026, 7, 26))


def test_has_episode_for_date_returns_false_when_file_is_missing(tmp_path):
    assert not has_episode_for_date(
        tmp_path / "questions-reponses.json",
        dt.date(2026, 7, 25),
    )


def test_append_episode_writes_source_id(tmp_path):
    output_path = tmp_path / "questions-reponses.json"

    append_episode_to_output(
        output_path,
        "Episode title",
        PUBLISHED_AT,
        [],
        source_id="episode-uuid",
    )

    episode = load_output_data(output_path)["episodes"][0]
    assert episode == {
        "date": "2026-07-25",
        "source_id": "episode-uuid",
        "title": "Episode title",
        "questions": [],
    }


def test_has_episode_for_source_id(tmp_path):
    output_path = tmp_path / "questions-reponses.json"
    append_episode_to_output(
        output_path,
        "Episode title",
        PUBLISHED_AT,
        [],
        source_id="episode-uuid",
    )

    assert has_episode_for_source_id(output_path, "episode-uuid")
    assert not has_episode_for_source_id(output_path, "other-uuid")


def test_get_processed_episode_keys_separates_source_ids_and_legacy_dates(tmp_path):
    output_path = tmp_path / "questions-reponses.json"
    write_output_data(
        output_path,
        {
            "episodes": [
                {
                    "date": "2026-07-25",
                    "source_id": "episode-uuid",
                    "title": "New",
                    "questions": [],
                },
                {
                    "date": "2026-07-24",
                    "title": "Legacy",
                    "questions": [],
                },
            ]
        },
    )

    source_ids, legacy_dates = get_processed_episode_keys(output_path)

    assert source_ids == {"episode-uuid"}
    assert legacy_dates == {"2026-07-24"}


def test_get_processed_episode_keys_returns_empty_sets_when_file_is_missing(tmp_path):
    assert get_processed_episode_keys(tmp_path / "missing.json") == (set(), set())


def test_get_processed_episode_keys_combines_multiple_output_files(tmp_path):
    generic_path = tmp_path / "questions-reponses.json"
    special_path = tmp_path / "questions-reponses-special-jeunes.json"
    write_output_data(
        generic_path,
        {
            "episodes": [
                {
                    "date": "2026-07-25",
                    "source_id": "generic-uuid",
                    "title": "Generic",
                    "questions": [],
                }
            ]
        },
    )
    write_output_data(
        special_path,
        {
            "episodes": [
                {
                    "date": "2026-07-24",
                    "source_id": "special-uuid",
                    "title": "Spécial jeunes",
                    "questions": [],
                },
                {
                    "date": "2026-07-23",
                    "title": "Legacy special",
                    "questions": [],
                },
            ]
        },
    )

    source_ids, legacy_dates = get_processed_episode_keys(generic_path, special_path)

    assert source_ids == {"generic-uuid", "special-uuid"}
    assert legacy_dates == {"2026-07-23"}


def test_load_output_data_rejects_invalid_json(tmp_path):
    output_path = tmp_path / "questions-reponses.json"
    output_path.write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_output_data(output_path)


@pytest.mark.parametrize("content", ["[]", '{"episodes": {}}', '{"other": []}'])
def test_load_output_data_rejects_invalid_structure(tmp_path, content):
    output_path = tmp_path / "questions-reponses.json"
    output_path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="episodes"):
        load_output_data(output_path)


def test_failed_write_preserves_existing_output_file(tmp_path, monkeypatch):
    output_path = tmp_path / "questions-reponses.json"
    write_output_data(
        output_path,
        {"episodes": [{"date": "2026-07-24", "title": "Old", "questions": []}]},
    )
    original_content = output_path.read_text(encoding="utf-8")

    def fail_dump(*args, **kwargs):
        raise RuntimeError("Disk full")

    monkeypatch.setattr(output_module.json, "dump", fail_dump)

    with pytest.raises(RuntimeError, match="Disk full"):
        append_episode_to_output(
            output_path,
            "Episode title",
            PUBLISHED_AT,
            [{"question": "Question ?", "answer": "Réponse.", "type": "Bleu"}],
        )

    assert output_path.read_text(encoding="utf-8") == original_content
    assert list(tmp_path.iterdir()) == [output_path]
