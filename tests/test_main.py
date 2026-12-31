from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

import mille_euros_transcript.workflow as workflow
from mille_euros_transcript.main import EXIT_QUOTA_EXCEEDED, main
from mille_euros_transcript.openapi import OpenApiAuthError
from mille_euros_transcript.quota import QuotaExceededError, QuotaStatus
from mille_euros_transcript.transcripts import TranscriptFetchError


def test_default_command_runs_daily_workflow(monkeypatch):
    calls = []
    monkeypatch.setattr(
        workflow,
        "run",
        lambda config_path: calls.append(config_path) or 0,
    )

    assert main(["--config", "custom.json"]) == 0
    assert calls == [Path("custom.json")]


def test_backfill_command_passes_options(monkeypatch):
    received: dict[str, object] = {}

    def fake_backfill(
        config_path,
        *,
        limit,
        from_date=None,
        to_date=None,
        dry_run=False,
    ):
        received.update(
            {
                "config_path": config_path,
                "limit": limit,
                "from_date": from_date,
                "to_date": to_date,
                "dry_run": dry_run,
            }
        )
        return 2

    monkeypatch.setattr(workflow, "backfill", fake_backfill)

    assert (
        main(
            [
                "backfill",
                "--config",
                "custom.json",
                "--limit",
                "5",
                "--from-date",
                "2026-01-01",
                "--to-date",
                "2026-01-31",
                "--dry-run",
            ]
        )
        == 0
    )
    assert received == {
        "config_path": Path("custom.json"),
        "limit": 5,
        "from_date": dt.date(2026, 1, 1),
        "to_date": dt.date(2026, 1, 31),
        "dry_run": True,
    }


@pytest.mark.parametrize(
    "arguments",
    [
        ["backfill"],
        ["backfill", "--limit", "0"],
        ["backfill", "--limit", "abc"],
        ["backfill", "--limit", "1", "--from-date", "not-a-date"],
        [
            "backfill",
            "--limit",
            "1",
            "--from-date",
            "2026-07-25",
            "--to-date",
            "2026-07-24",
        ],
    ],
)
def test_backfill_rejects_invalid_cli_arguments(arguments):
    with pytest.raises(SystemExit) as error:
        main(arguments)

    assert error.value.code == 2


def test_quota_status_prints_usage(monkeypatch, capsys):
    config_paths: list[object] = []

    def fake_status(config_path):
        config_paths.append(config_path)
        return QuotaStatus(used=3, budget=900, remaining=897, resume_at=None)

    monkeypatch.setattr(workflow, "get_quota_status", fake_status)

    assert main(["quota-status", "--config", "custom.json"]) == 0
    assert config_paths == [Path("custom.json")]
    output = capsys.readouterr().out
    assert "3/900 used, 897 remaining" in output
    assert "Next call allowed" not in output


def test_quota_status_prints_resume_time(monkeypatch, capsys):
    resume_at = dt.datetime(2026, 7, 26, 12, 0, tzinfo=dt.timezone.utc)
    monkeypatch.setattr(
        workflow,
        "get_quota_status",
        lambda config_path: QuotaStatus(
            used=900,
            budget=900,
            remaining=0,
            resume_at=resume_at,
        ),
    )

    assert main(["quota-status"]) == 0
    output = capsys.readouterr().out
    assert "900/900 used, 0 remaining" in output
    assert f"Next call allowed at {resume_at.isoformat()}." in output


def test_daily_run_returns_dedicated_exit_code_when_quota_exceeded(monkeypatch):
    def fail_run(config_path):
        raise QuotaExceededError("quota exhausted")

    monkeypatch.setattr(workflow, "run", fail_run)

    assert main([]) == EXIT_QUOTA_EXCEEDED


def test_backfill_returns_dedicated_exit_code_when_quota_exceeded(monkeypatch):
    def fail_backfill(*args, **kwargs):
        raise QuotaExceededError("quota exhausted")

    monkeypatch.setattr(workflow, "backfill", fail_backfill)

    assert main(["backfill", "--limit", "1"]) == EXIT_QUOTA_EXCEEDED


def test_openapi_auth_error_returns_failure(monkeypatch):
    def fail_run(config_path):
        raise OpenApiAuthError("bad token")

    monkeypatch.setattr(workflow, "run", fail_run)

    assert main([]) == 1


def test_transcript_fetch_error_returns_failure(monkeypatch):
    def fail_run(config_path):
        raise TranscriptFetchError("Radio France transcript request returned HTTP 503.")

    monkeypatch.setattr(workflow, "run", fail_run)

    assert main([]) == 1


@pytest.mark.parametrize("command", ["batch", "download-models"])
def test_removed_commands_are_rejected(command):
    with pytest.raises(SystemExit) as error:
        main([command])

    assert error.value.code == 2
