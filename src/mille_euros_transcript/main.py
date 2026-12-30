from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG_PATH, load_config


EXIT_QUOTA_EXCEEDED = 75


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mille-euros-transcript",
        description="Fetch, transcribe, and extract Le Jeu des 1000 euros questions into a JSON file.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the JSON configuration file.",
    )

    return parser


def _build_batch_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mille-euros-transcript batch",
        description=(
            "Transcribe and extract a manifest of episodes with resumable SQLite state."
        ),
    )
    parser.add_argument("manifest", type=Path, help="Episode manifest (JSON or JSONL).")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the JSON configuration file.",
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=None,
        help="SQLite state path (default: <output_dir>/batch-state.sqlite3).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N manifest entries.",
    )
    parser.add_argument(
        "--download-workers",
        type=int,
        default=4,
        help="Concurrent downloads and ffmpeg decodes (default: 4).",
    )
    parser.add_argument(
        "--extract-workers",
        type=int,
        default=4,
        help="Concurrent OpenCode Go extraction requests (default: 4).",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Maximum attempts per episode and stage (default: 3).",
    )
    parser.add_argument(
        "--skip-extraction",
        action="store_true",
        help="Only transcribe; keep transcripts in the state database for later extraction.",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Do not update the aggregated questions JSON file.",
    )
    parser.add_argument(
        "--export-path",
        type=Path,
        default=None,
        help="Aggregated questions JSON path (default: <output_dir>/questions-reponses.json).",
    )

    return parser


def _build_backfill_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mille-euros-transcript backfill",
        description=(
            "Process older unprocessed episodes from the Radio France Open API, "
            "newest first."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the JSON configuration file.",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        required=True,
        help="Maximum number of episodes to process.",
    )
    parser.add_argument(
        "--from-date",
        type=_parse_date,
        default=None,
        help="Only process episodes published on or after this date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--to-date",
        type=_parse_date,
        default=None,
        help="Only process episodes published on or before this date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List the episodes that would be processed without downloading or transcribing.",
    )

    return parser


def _build_quota_status_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mille-euros-transcript quota-status",
        description=(
            "Show the Radio France Open API call budget used over the last 24 hours."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the JSON configuration file.",
    )

    return parser


def _build_download_models_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mille-euros-transcript download-models",
        description="Download local transcription GGUF models from Hugging Face.",
    )
    parser.add_argument(
        "models",
        nargs="*",
        help="Model names to download (default: cohere-transcribe-2.0-nano, cohere-transcribe-2.0).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("models"),
        help="Destination directory (default: models).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Download again even when a file with the expected size exists.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)

    if arguments and arguments[0] == "batch":
        return _run_batch_command(arguments[1:])

    if arguments and arguments[0] == "backfill":
        return _run_backfill_command(arguments[1:])

    if arguments and arguments[0] == "quota-status":
        return _run_quota_status_command(arguments[1:])

    if arguments and arguments[0] == "download-models":
        return _run_download_models_command(arguments[1:])

    args = build_parser().parse_args(arguments)

    from .workflow import run

    return _handle_openapi_errors(lambda: run(args.config))


def _handle_openapi_errors(action: Callable[[], Any]) -> int:
    from .openapi import OpenApiError
    from .quota import QuotaExceededError

    try:
        action()
    except QuotaExceededError as exc:
        logging.warning("%s", exc)
        return EXIT_QUOTA_EXCEEDED
    except OpenApiError as exc:
        logging.error("%s", exc)
        return 1

    return 0


def _run_backfill_command(arguments: Sequence[str]) -> int:
    parser = _build_backfill_parser()
    args = parser.parse_args(list(arguments))

    if (
        args.from_date is not None
        and args.to_date is not None
        and args.from_date > args.to_date
    ):
        parser.error("--from-date must be on or before --to-date")

    from .workflow import backfill

    return _handle_openapi_errors(
        lambda: backfill(
            args.config,
            limit=args.limit,
            from_date=args.from_date,
            to_date=args.to_date,
            dry_run=args.dry_run,
        )
    )


def _run_quota_status_command(arguments: Sequence[str]) -> int:
    args = _build_quota_status_parser().parse_args(list(arguments))

    from .workflow import get_quota_status

    status = get_quota_status(args.config)
    print(
        "Radio France Open API calls (rolling 24 hours): "
        f"{status.used}/{status.budget} used, {status.remaining} remaining."
    )
    if status.resume_at is not None:
        print(f"Next call allowed at {status.resume_at.isoformat()}.")

    return 0


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc

    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")

    return parsed


def _parse_date(value: str) -> dt.date:
    try:
        return dt.date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must use YYYY-MM-DD format") from exc


def _run_batch_command(arguments: Sequence[str]) -> int:
    from .batch import run_batch
    from .logging_config import configure_logging

    args = _build_batch_parser().parse_args(list(arguments))
    config = load_config(args.config)
    configure_logging(config.paths.log_dir)

    state_path = args.state or config.paths.output_dir / "batch-state.sqlite3"
    export_path = None

    if not args.no_export:
        export_path = args.export_path or config.paths.output_dir / "questions-reponses.json"

    summary = run_batch(
        config,
        args.manifest,
        state_path=state_path,
        limit=args.limit,
        download_workers=args.download_workers,
        extract_workers=args.extract_workers,
        max_attempts=args.max_attempts,
        skip_extraction=args.skip_extraction,
        export_path=export_path,
    )

    return 1 if summary.failed_transcriptions or summary.failed_extractions else 0


def _run_download_models_command(arguments: Sequence[str]) -> int:
    from .models import DEFAULT_MODEL_NAMES, download_model

    args = _build_download_models_parser().parse_args(list(arguments))
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
    names = args.models or list(DEFAULT_MODEL_NAMES)

    for name in names:
        download_model(name, args.dest, force=args.force)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
