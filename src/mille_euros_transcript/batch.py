from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
import logging
import shutil
import sqlite3
import tempfile
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from .audio import download_audio_file, get_audio_file_suffix
from .config import AppConfig
from .local_asr import LocalTranscriber, TranscriptionResult, decode_audio_to_pcm
from .output import (
    DEFAULT_SPECIAL_OUTPUT_FILE_NAME,
    DEFAULT_SPECIAL_TITLE_KEYWORDS,
    is_special_episode,
    load_output_data,
    write_output_data,
)

STATUS_PENDING = "pending"
STATUS_TRANSCRIBED = "transcribed"
STATUS_TRANSCRIBE_FAILED = "transcribe_failed"
STATUS_EXTRACTED = "extracted"
STATUS_EXTRACT_FAILED = "extract_failed"
FAILED_STATUSES = (STATUS_TRANSCRIBE_FAILED, STATUS_EXTRACT_FAILED)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id TEXT PRIMARY KEY,
    audio_url TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    published_date TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    transcript TEXT,
    transcription_model TEXT,
    transcription_backend TEXT,
    audio_seconds REAL,
    transcription_seconds REAL,
    used_fallback INTEGER NOT NULL DEFAULT 0,
    primary_issues TEXT NOT NULL DEFAULT '[]',
    final_issues TEXT NOT NULL DEFAULT '[]',
    questions_json TEXT,
    last_error TEXT,
    transcribe_attempts INTEGER NOT NULL DEFAULT 0,
    extract_attempts INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
)
"""


@dataclass(frozen=True)
class Episode:
    id: str
    audio_url: str
    title: str
    date: str | None


@dataclass(frozen=True)
class BatchSummary:
    imported: int
    transcribed: int
    extracted: int
    fallback_transcriptions: int
    failed_transcriptions: int
    failed_extractions: int
    status_counts: dict[str, int]


@dataclass
class _RunTotals:
    transcribed: int = 0
    extracted: int = 0
    fallback: int = 0


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _normalize_date(value: Any) -> str | None:
    if value is None:
        return None

    if isinstance(value, dt.datetime):
        return value.date().isoformat()

    if isinstance(value, dt.date):
        return value.isoformat()

    text = str(value).strip()
    if not text:
        return None

    try:
        return dt.date.fromisoformat(text[:10]).isoformat()
    except ValueError:
        pass

    try:
        return parsedate_to_datetime(text).date().isoformat()
    except (TypeError, ValueError):
        return None


def load_episode_manifest(manifest_path: Path) -> list[Episode]:
    path = Path(manifest_path)

    if not path.is_file():
        raise FileNotFoundError(f"Episode manifest not found: {path}")

    text = path.read_text(encoding="utf-8")

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        items: list[Any] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                items.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in manifest {path} on line {line_number}: {exc}"
                ) from exc
    else:
        if isinstance(parsed, dict):
            raw_items = parsed.get("episodes")
            if not isinstance(raw_items, list):
                raise ValueError(
                    f"Manifest {path} must be a list of episodes or an object with an "
                    "'episodes' list."
                )
            items = raw_items
        elif isinstance(parsed, list):
            items = parsed
        else:
            raise ValueError(
                f"Manifest {path} must be a list of episodes or an object with an "
                "'episodes' list."
            )

    episodes: list[Episode] = []
    seen_ids: set[str] = set()

    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Manifest entry {index} must be an object.")

        audio_url = item.get("audio_url")
        if not isinstance(audio_url, str) or not audio_url.strip():
            raise ValueError(
                f"Manifest entry {index} must contain a non-empty 'audio_url'."
            )
        audio_url = audio_url.strip()

        raw_id = item.get("id") or item.get("guid")
        if raw_id is None or not str(raw_id).strip():
            episode_id = hashlib.sha1(audio_url.encode("utf-8")).hexdigest()[:16]
        else:
            episode_id = str(raw_id).strip()

        if episode_id in seen_ids:
            raise ValueError(f"Duplicate episode id in manifest: {episode_id}")
        seen_ids.add(episode_id)

        published_value = item.get("date")
        if published_value is None:
            published_value = item.get("published_at")
        if published_value is None:
            published_value = item.get("published")

        episodes.append(
            Episode(
                id=episode_id,
                audio_url=audio_url,
                title=str(item.get("title") or "").strip(),
                date=_normalize_date(published_value),
            )
        )

    if not episodes:
        raise ValueError(f"Manifest {path} does not contain any episodes.")

    return episodes


class BatchState:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(_SCHEMA)
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    def import_episodes(self, episodes: Iterable[Episode]) -> int:
        now = _now()

        with closing(self._connect()) as connection:
            before = int(
                connection.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            )

            for episode in episodes:
                connection.execute(
                    """
                    INSERT INTO episodes (
                        id, audio_url, title, published_date, status, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        audio_url = excluded.audio_url,
                        title = CASE
                            WHEN excluded.title <> '' THEN excluded.title
                            ELSE episodes.title
                        END,
                        published_date = COALESCE(
                            excluded.published_date,
                            episodes.published_date
                        ),
                        updated_at = excluded.updated_at
                    """,
                    (
                        episode.id,
                        episode.audio_url,
                        episode.title,
                        episode.date,
                        STATUS_PENDING,
                        now,
                    ),
                )

            connection.commit()
            after = int(
                connection.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            )

        return after - before

    def get_episode(self, episode_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM episodes WHERE id = ?",
                (episode_id,),
            ).fetchone()

        return dict(row) if row is not None else None

    def list_for_transcription(self, max_attempts: int) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT * FROM episodes
                WHERE status IN (?, ?) AND transcribe_attempts < ?
                ORDER BY COALESCE(published_date, ''), id
                """,
                (STATUS_PENDING, STATUS_TRANSCRIBE_FAILED, max_attempts),
            ).fetchall()

        return [dict(row) for row in rows]

    def list_for_extraction(self, max_attempts: int) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT * FROM episodes
                WHERE status IN (?, ?) AND extract_attempts < ?
                ORDER BY COALESCE(published_date, ''), id
                """,
                (STATUS_TRANSCRIBED, STATUS_EXTRACT_FAILED, max_attempts),
            ).fetchall()

        return [dict(row) for row in rows]

    def begin_transcription(self, episode_id: str) -> None:
        self._execute(
            """
            UPDATE episodes
            SET transcribe_attempts = transcribe_attempts + 1, updated_at = ?
            WHERE id = ?
            """,
            (_now(), episode_id),
        )

    def mark_transcribed(self, episode_id: str, result: TranscriptionResult) -> None:
        self._execute(
            """
            UPDATE episodes
            SET status = ?,
                transcript = ?,
                transcription_model = ?,
                transcription_backend = ?,
                audio_seconds = ?,
                transcription_seconds = ?,
                used_fallback = ?,
                primary_issues = ?,
                final_issues = ?,
                last_error = NULL,
                updated_at = ?
            WHERE id = ?
            """,
            (
                STATUS_TRANSCRIBED,
                result.text,
                str(result.model_path),
                result.backend,
                result.audio_seconds,
                result.elapsed_seconds,
                1 if result.used_fallback else 0,
                json.dumps(list(result.primary_issues)),
                json.dumps(list(result.final_issues)),
                _now(),
                episode_id,
            ),
        )

    def mark_transcription_failed(self, episode_id: str, error: str) -> None:
        self._execute(
            """
            UPDATE episodes
            SET status = ?, last_error = ?, updated_at = ?
            WHERE id = ?
            """,
            (STATUS_TRANSCRIBE_FAILED, error[:4000], _now(), episode_id),
        )

    def begin_extraction(self, episode_id: str) -> None:
        self._execute(
            """
            UPDATE episodes
            SET extract_attempts = extract_attempts + 1, updated_at = ?
            WHERE id = ?
            """,
            (_now(), episode_id),
        )

    def mark_extracted(self, episode_id: str, questions: list[dict[str, Any]]) -> None:
        self._execute(
            """
            UPDATE episodes
            SET status = ?,
                questions_json = ?,
                last_error = NULL,
                updated_at = ?
            WHERE id = ?
            """,
            (
                STATUS_EXTRACTED,
                json.dumps(questions, ensure_ascii=False),
                _now(),
                episode_id,
            ),
        )

    def mark_extraction_failed(self, episode_id: str, error: str) -> None:
        self._execute(
            """
            UPDATE episodes
            SET status = ?, last_error = ?, updated_at = ?
            WHERE id = ?
            """,
            (STATUS_EXTRACT_FAILED, error[:4000], _now(), episode_id),
        )

    def status_counts(self) -> dict[str, int]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT status, COUNT(*) AS count FROM episodes GROUP BY status"
            ).fetchall()

        return {str(row["status"]): int(row["count"]) for row in rows}

    def list_extracted(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, title, published_date, questions_json
                FROM episodes
                WHERE status = ? AND questions_json IS NOT NULL
                ORDER BY COALESCE(published_date, ''), id
                """,
                (STATUS_EXTRACTED,),
            ).fetchall()

        return [dict(row) for row in rows]

    def list_failures(self, limit: int = 20) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, title, status, last_error
                FROM episodes
                WHERE status IN (?, ?)
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (STATUS_TRANSCRIBE_FAILED, STATUS_EXTRACT_FAILED, limit),
            ).fetchall()

        return [dict(row) for row in rows]

    def _execute(self, statement: str, parameters: tuple[Any, ...]) -> None:
        with closing(self._connect()) as connection:
            connection.execute(statement, parameters)
            connection.commit()


def run_batch(
    config: AppConfig,
    manifest_path: Path,
    *,
    state_path: Path,
    limit: int | None = None,
    download_workers: int = 4,
    extract_workers: int = 4,
    max_attempts: int = 3,
    skip_extraction: bool = False,
    export_path: Path | None = None,
) -> BatchSummary:
    if download_workers < 1:
        raise ValueError("download_workers must be at least 1.")
    if extract_workers < 1:
        raise ValueError("extract_workers must be at least 1.")
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1.")

    if config.local_transcription.engine != "transcribe_cpp":
        raise ValueError(
            "Batch transcription requires local_transcription.engine = 'transcribe_cpp' "
            "in the configuration."
        )

    episodes = load_episode_manifest(manifest_path)
    if limit is not None:
        episodes = episodes[:limit]

    state = BatchState(state_path)
    imported = state.import_episodes(episodes)
    logging.info(
        "Batch state: %s (%d new episodes imported from %s).",
        state_path,
        imported,
        manifest_path,
    )

    totals = _RunTotals()
    transcriber: LocalTranscriber | None = None
    client = None if skip_extraction else _create_opencode_go_client(config)
    extract_pool: concurrent.futures.ThreadPoolExecutor | None = None

    if not skip_extraction:
        extract_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=extract_workers,
            thread_name_prefix="mille-extract",
        )

    try:
        pending_transcription = state.list_for_transcription(max_attempts)

        if pending_transcription:
            transcriber = LocalTranscriber(config.local_transcription)
            work_dir = Path(
                tempfile.mkdtemp(prefix="mille-euros-batch-", dir=state.path.parent)
            )

            try:
                while True:
                    todo = state.list_for_transcription(max_attempts)
                    if not todo:
                        break

                    round_stats = _run_transcription_round(
                        config=config,
                        state=state,
                        episodes=todo,
                        transcriber=transcriber,
                        client=client,
                        extract_pool=extract_pool,
                        skip_extraction=skip_extraction,
                        download_workers=download_workers,
                        work_dir=work_dir,
                    )
                    totals.transcribed += round_stats.transcribed
                    totals.extracted += round_stats.extracted
                    totals.fallback += round_stats.fallback
            finally:
                transcriber.close()
                transcriber = None
                shutil.rmtree(work_dir, ignore_errors=True)

        if not skip_extraction:
            assert extract_pool is not None
            assert client is not None

            while True:
                todo_extract = state.list_for_extraction(max_attempts)
                if not todo_extract:
                    break

                extracted = _run_extraction_round(
                    config=config,
                    state=state,
                    episodes=todo_extract,
                    client=client,
                    extract_pool=extract_pool,
                )
                totals.extracted += extracted
    finally:
        if extract_pool is not None:
            extract_pool.shutdown(wait=True)
        if transcriber is not None:
            transcriber.close()

    status_counts = state.status_counts()
    failed_transcriptions = status_counts.get(STATUS_TRANSCRIBE_FAILED, 0)
    failed_extractions = status_counts.get(STATUS_EXTRACT_FAILED, 0)

    if export_path is not None:
        exported = export_batch_output(
            state,
            export_path,
            special_title_keywords=config.special_episodes.title_keywords,
            special_output_file_name=config.special_episodes.output_file,
        )
        logging.info("Exported %d extracted episodes to %s.", exported, export_path)

    summary = BatchSummary(
        imported=imported,
        transcribed=totals.transcribed,
        extracted=totals.extracted,
        fallback_transcriptions=totals.fallback,
        failed_transcriptions=failed_transcriptions,
        failed_extractions=failed_extractions,
        status_counts=status_counts,
    )
    logging.info(
        "Batch finished: imported=%d transcribed=%d extracted=%d fallback=%d "
        "failed_transcriptions=%d failed_extractions=%d statuses=%s",
        summary.imported,
        summary.transcribed,
        summary.extracted,
        summary.fallback_transcriptions,
        summary.failed_transcriptions,
        summary.failed_extractions,
        summary.status_counts,
    )

    for failure in state.list_failures():
        logging.warning(
            "Failed episode %s (%s) status=%s error=%s",
            failure["id"],
            failure["title"],
            failure["status"],
            failure["last_error"],
        )

    return summary


def _create_opencode_go_client(config: AppConfig) -> Any:
    from .extraction import create_opencode_go_client

    return create_opencode_go_client(
        config.opencode_api_key,
        timeout_seconds=config.extraction_timeout_seconds,
    )


def _run_transcription_round(
    *,
    config: AppConfig,
    state: BatchState,
    episodes: list[dict[str, Any]],
    transcriber: LocalTranscriber,
    client: Any | None,
    extract_pool: concurrent.futures.ThreadPoolExecutor | None,
    skip_extraction: bool,
    download_workers: int,
    work_dir: Path,
) -> _RunTotals:
    stats = _RunTotals()
    total = len(episodes)
    completed = 0
    extraction_futures: list[concurrent.futures.Future[bool]] = []

    def prepare_pcm(episode: dict[str, Any]) -> Any:
        suffix = get_audio_file_suffix(str(episode["audio_url"]))
        digest = hashlib.sha1(str(episode["id"]).encode("utf-8")).hexdigest()
        audio_path = work_dir / f"{digest}{suffix}"

        try:
            download_audio_file(
                str(episode["audio_url"]),
                audio_path,
                config.request_timeout_seconds,
            )
            return decode_audio_to_pcm(audio_path)
        finally:
            audio_path.unlink(missing_ok=True)

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=download_workers,
        thread_name_prefix="mille-download",
    ) as io_pool:
        iterator = iter(episodes)
        in_flight: dict[concurrent.futures.Future[Any], dict[str, Any]] = {}

        def submit_next() -> None:
            try:
                episode = next(iterator)
            except StopIteration:
                return

            in_flight[io_pool.submit(prepare_pcm, episode)] = episode

        for _ in range(download_workers):
            submit_next()

        while in_flight:
            done, _ = concurrent.futures.wait(
                in_flight,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )

            for future in done:
                episode = in_flight.pop(future)
                submit_next()
                completed += 1
                episode_id = str(episode["id"])
                state.begin_transcription(episode_id)

                try:
                    pcm = future.result()
                    result = transcriber.transcribe_pcm(pcm)
                except Exception as exc:
                    logging.exception(
                        "[%d/%d] Transcription failed for %s (%s): %s",
                        completed,
                        total,
                        episode_id,
                        episode["title"],
                        exc,
                    )
                    state.mark_transcription_failed(
                        episode_id,
                        f"{type(exc).__name__}: {exc}",
                    )
                    continue

                state.mark_transcribed(episode_id, result)
                stats.transcribed += 1
                if result.used_fallback:
                    stats.fallback += 1

                logging.info(
                    "[%d/%d] Transcribed %s (%s): %.1fs audio in %.1fs "
                    "(%.0fx, backend=%s, fallback=%s)",
                    completed,
                    total,
                    episode_id,
                    episode["title"],
                    result.audio_seconds,
                    result.elapsed_seconds,
                    result.realtime_factor,
                    result.backend,
                    result.used_fallback,
                )

                if not skip_extraction:
                    assert extract_pool is not None
                    assert client is not None
                    extraction_futures.append(
                        extract_pool.submit(
                            _extract_episode,
                            state,
                            config,
                            client,
                            episode_id,
                        )
                    )

    for future in concurrent.futures.as_completed(extraction_futures):
        if future.result():
            stats.extracted += 1

    return stats


def _run_extraction_round(
    *,
    config: AppConfig,
    state: BatchState,
    episodes: list[dict[str, Any]],
    client: Any,
    extract_pool: concurrent.futures.ThreadPoolExecutor,
) -> int:
    futures = [
        extract_pool.submit(
            _extract_episode,
            state,
            config,
            client,
            str(episode["id"]),
        )
        for episode in episodes
    ]

    return sum(1 for future in futures if future.result())


def _extract_episode(
    state: BatchState,
    config: AppConfig,
    client: Any,
    episode_id: str,
) -> bool:
    from .extraction import extract_questions_and_answers

    episode = state.get_episode(episode_id)
    if episode is None or not episode.get("transcript"):
        logging.error("Cannot extract questions for %s: transcript is missing.", episode_id)
        return False

    state.begin_extraction(episode_id)

    try:
        extracted = extract_questions_and_answers(
            str(episode["transcript"]),
            config.opencode_model,
            config.question_types,
            client,
        )
        questions = extracted.get("questions")

        if not isinstance(questions, list):
            raise ValueError("Extraction response does not contain a 'questions' list.")

        state.mark_extracted(episode_id, questions)
    except Exception as exc:
        logging.exception(
            "Question extraction failed for %s (%s): %s",
            episode_id,
            episode["title"],
            exc,
        )
        state.mark_extraction_failed(episode_id, f"{type(exc).__name__}: {exc}")
        return False

    logging.info(
        "Extracted %d questions for %s (%s).",
        len(questions),
        episode_id,
        episode["title"],
    )

    return True


def export_batch_output(
    state: BatchState,
    output_path: Path,
    *,
    special_title_keywords: str | Iterable[str] = DEFAULT_SPECIAL_TITLE_KEYWORDS,
    special_output_file_name: str = DEFAULT_SPECIAL_OUTPUT_FILE_NAME,
) -> int:
    generic_output = Path(output_path)
    special_output = generic_output.parent / special_output_file_name

    def destination_for(title: str) -> Path:
        if is_special_episode(title, special_title_keywords):
            return special_output
        return generic_output

    merged_by_path: dict[Path, dict[tuple[str, str], dict[str, Any]]] = {
        generic_output: {},
        special_output: {},
    }

    for existing_path in (generic_output, special_output):
        if not existing_path.exists():
            continue

        for episode in load_output_data(existing_path).get("episodes", []):
            if not isinstance(episode, dict):
                continue

            title = str(episode.get("title") or "")
            key = (str(episode.get("date") or ""), title)
            merged_by_path[destination_for(title)][key] = episode

    rows = state.list_extracted()

    for row in rows:
        questions = json.loads(str(row["questions_json"] or "[]"))
        date = str(row["published_date"] or "")
        title = str(row["title"] or row["id"])
        merged_by_path[destination_for(title)][(date, title)] = {
            "date": date,
            "title": title,
            "questions": questions,
        }

    for destination, merged in merged_by_path.items():
        if (
            destination == special_output
            and not merged
            and not destination.exists()
        ):
            continue

        episodes = sorted(
            merged.values(),
            key=lambda item: (
                str(item.get("date") or "") == "",
                str(item.get("date") or ""),
                str(item.get("title") or ""),
            ),
        )
        write_output_data(destination, {"episodes": episodes})

    return len(rows)
