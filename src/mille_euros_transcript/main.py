from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG_PATH


EXIT_QUOTA_EXCEEDED = 75


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mille-euros-transcript",
        description="Fetch transcripts and extract Le Jeu des 1000 euros questions into a JSON file.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the JSON configuration file.",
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
        help="List the episodes that would be processed without extracting questions.",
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


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)

    if arguments and arguments[0] == "backfill":
        return _run_backfill_command(arguments[1:])

    if arguments and arguments[0] == "quota-status":
        return _run_quota_status_command(arguments[1:])

    args = build_parser().parse_args(arguments)

    from .workflow import run

    return _handle_command_errors(lambda: run(args.config))


def _handle_command_errors(action: Callable[[], Any]) -> int:
    from .openapi import OpenApiError
    from .quota import QuotaExceededError
    from .transcripts import TranscriptFetchError

    try:
        action()
    except QuotaExceededError as exc:
        logging.warning("%s", exc)
        return EXIT_QUOTA_EXCEEDED
    except (OpenApiError, TranscriptFetchError) as exc:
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

    return _handle_command_errors(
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


if __name__ == "__main__":
    raise SystemExit(main())
