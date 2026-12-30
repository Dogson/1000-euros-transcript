from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
from pathlib import Path
from typing import Any

OUTPUT_FILE_NAME = "questions-reponses.json"


def get_output_file_path(output_dir: Path) -> Path:
    return output_dir / OUTPUT_FILE_NAME


def load_output_data(output_path: Path) -> dict[str, Any]:
    if not output_path.exists():
        return {"episodes": []}

    with output_path.open(encoding="utf-8") as output_file:
        try:
            data = json.load(output_file)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in output file {output_path}: {exc}") from exc

    if not isinstance(data, dict) or not isinstance(data.get("episodes"), list):
        raise ValueError(
            f"Output file {output_path} must contain an object with an 'episodes' list."
        )

    return data


def has_episode_for_date(output_path: Path, published_date: dt.date) -> bool:
    target_date = published_date.isoformat()

    return any(
        isinstance(episode, dict) and episode.get("date") == target_date
        for episode in load_output_data(output_path)["episodes"]
    )


def has_episode_for_source_id(output_path: Path, source_id: str) -> bool:
    return any(
        isinstance(episode, dict) and episode.get("source_id") == source_id
        for episode in load_output_data(output_path)["episodes"]
    )


def get_processed_episode_keys(output_path: Path) -> tuple[set[str], set[str]]:
    """Return processed source IDs and dates of legacy entries without one."""
    source_ids: set[str] = set()
    legacy_dates: set[str] = set()

    for episode in load_output_data(output_path)["episodes"]:
        if not isinstance(episode, dict):
            continue

        source_id = episode.get("source_id")
        if isinstance(source_id, str) and source_id:
            source_ids.add(source_id)
            continue

        date_value = episode.get("date")
        if isinstance(date_value, str) and date_value:
            legacy_dates.add(date_value)

    return source_ids, legacy_dates


def append_episode_to_output(
    output_path: Path,
    title: str,
    published_at: dt.datetime,
    questions: list[dict[str, Any]],
    *,
    source_id: str | None = None,
) -> None:
    data = load_output_data(output_path)
    episode: dict[str, Any] = {
        "date": published_at.date().isoformat(),
    }

    if source_id:
        episode["source_id"] = source_id

    episode["title"] = title
    episode["questions"] = [
        {
            "question": str(item["question"]),
            "answer": str(item["answer"]),
            "type": str(item["type"]),
        }
        for item in questions
    ]
    data["episodes"].append(episode)
    write_output_data(output_path, data)


def write_output_data(output_path: Path, data: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(data, temporary_file, ensure_ascii=False, indent=2)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
