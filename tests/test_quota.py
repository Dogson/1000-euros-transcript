from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from mille_euros_transcript.quota import (
    OpenApiQuotaGuard,
    QuotaStatus,
    QuotaExceededError,
    get_quota_state_path,
)


START = dt.datetime(2026, 7, 25, 12, 0, tzinfo=dt.timezone.utc)


class FakeClock:
    def __init__(self, start: dt.datetime = START) -> None:
        self.now = start

    def __call__(self) -> dt.datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += dt.timedelta(**kwargs)


def _make_guard(
    tmp_path: Path,
    *,
    budget: int = 2,
    clock: FakeClock | None = None,
    sleep=None,
    min_interval_seconds: float = 0,
) -> OpenApiQuotaGuard:
    return OpenApiQuotaGuard(
        get_quota_state_path(tmp_path / "output"),
        call_budget=budget,
        min_interval_seconds=min_interval_seconds,
        clock=clock or FakeClock(),
        sleep=sleep,
    )


def test_get_quota_state_path_uses_output_state_directory(tmp_path):
    assert get_quota_state_path(tmp_path / "output") == (
        tmp_path / "output" / "state" / "openapi-quota.json"
    )


def test_consume_enforces_rolling_call_budget_and_persists_calls(tmp_path):
    clock = FakeClock()
    guard = _make_guard(tmp_path, budget=2, clock=clock)

    guard.consume()
    guard.consume()

    with pytest.raises(QuotaExceededError) as error:
        guard.consume()

    assert error.value.resume_at == START + dt.timedelta(hours=24)
    state_path = get_quota_state_path(tmp_path / "output")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["calls"] == [START.isoformat(), START.isoformat()]
    assert state["blocked_until"] is None


def test_quota_window_slides_after_24_hours(tmp_path):
    clock = FakeClock()
    guard = _make_guard(tmp_path, budget=2, clock=clock)

    guard.consume()
    clock.advance(hours=1)
    guard.consume()

    clock.advance(hours=23)
    guard.consume()

    with pytest.raises(QuotaExceededError) as error:
        guard.consume()

    assert error.value.resume_at == START + dt.timedelta(hours=25)


def test_quota_state_is_shared_across_guard_instances(tmp_path):
    clock = FakeClock()
    first = _make_guard(tmp_path, budget=1, clock=clock)
    first.consume()

    second = _make_guard(tmp_path, budget=1, clock=clock)

    with pytest.raises(QuotaExceededError) as error:
        second.consume()

    assert error.value.resume_at == START + dt.timedelta(hours=24)


@pytest.mark.parametrize(
    "content, message",
    [
        ("{not json", "Invalid JSON in quota state"),
        ('{"calls": "not-a-list"}', "calls"),
        ('{"calls": [42]}', "invalid timestamp"),
        ('{"calls": ["not-a-timestamp"]}', "invalid timestamp"),
    ],
)
def test_quota_guard_rejects_invalid_state_file(tmp_path, content, message):
    state_path = get_quota_state_path(tmp_path / "output")
    state_path.parent.mkdir(parents=True)
    state_path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        _make_guard(tmp_path)


def test_block_until_prevents_calls_and_persists(tmp_path):
    clock = FakeClock()
    guard = _make_guard(tmp_path, budget=5, clock=clock)
    blocked_until = START + dt.timedelta(minutes=5)

    guard.block_until(blocked_until)

    with pytest.raises(QuotaExceededError) as error:
        guard.consume()

    assert error.value.resume_at == blocked_until
    reloaded = _make_guard(tmp_path, budget=5, clock=clock)
    assert reloaded.status().resume_at == blocked_until

    clock.advance(minutes=5)
    reloaded.consume()
    assert reloaded.status().used == 1


def test_block_until_keeps_the_latest_block(tmp_path):
    clock = FakeClock()
    guard = _make_guard(tmp_path, budget=5, clock=clock)
    later = START + dt.timedelta(hours=2)

    guard.block_until(later)
    guard.block_until(START + dt.timedelta(hours=1))

    assert guard.status().resume_at == later


def test_status_reports_used_remaining_and_resume_time(tmp_path):
    clock = FakeClock()
    guard = _make_guard(tmp_path, budget=2, clock=clock)

    assert guard.status() == QuotaStatus(
        used=0,
        budget=2,
        remaining=2,
        resume_at=None,
    )

    guard.consume()
    assert guard.status() == QuotaStatus(
        used=1,
        budget=2,
        remaining=1,
        resume_at=None,
    )

    guard.consume()
    assert guard.status() == QuotaStatus(
        used=2,
        budget=2,
        remaining=0,
        resume_at=START + dt.timedelta(hours=24),
    )


def test_minimum_interval_sleeps_between_calls(tmp_path):
    clock = FakeClock()
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.advance(seconds=seconds)

    guard = _make_guard(
        tmp_path,
        budget=5,
        clock=clock,
        sleep=fake_sleep,
        min_interval_seconds=0.25,
    )

    guard.consume()
    guard.consume()

    assert sleeps == [pytest.approx(0.25)]
    state = json.loads(
        get_quota_state_path(tmp_path / "output").read_text(encoding="utf-8")
    )
    assert len(state["calls"]) == 2
    assert state["calls"][1] == (START + dt.timedelta(seconds=0.25)).isoformat()


@pytest.mark.parametrize("budget", [0, -1, 1001])
def test_guard_rejects_invalid_budget(tmp_path, budget):
    with pytest.raises(ValueError, match="budget"):
        _make_guard(tmp_path, budget=budget)


def test_guard_rejects_negative_min_interval(tmp_path):
    with pytest.raises(ValueError, match="interval"):
        _make_guard(tmp_path, min_interval_seconds=-1)
