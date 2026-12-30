from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_CALL_BUDGET = 900
MAX_CALL_BUDGET = 1000
QUOTA_WINDOW = dt.timedelta(hours=24)
DEFAULT_MIN_REQUEST_INTERVAL_SECONDS = 0.25
QUOTA_STATE_DIRECTORY_NAME = "state"
QUOTA_STATE_FILE_NAME = "openapi-quota.json"


class QuotaExceededError(RuntimeError):
    def __init__(
        self,
        message: str,
        resume_at: dt.datetime | None = None,
    ) -> None:
        super().__init__(message)
        self.resume_at = resume_at


@dataclass(frozen=True)
class QuotaStatus:
    used: int
    budget: int
    remaining: int
    resume_at: dt.datetime | None


def get_quota_state_path(output_dir: Path) -> Path:
    return output_dir / QUOTA_STATE_DIRECTORY_NAME / QUOTA_STATE_FILE_NAME


class OpenApiQuotaGuard:
    """Tracks Radio France Open API calls in a rolling 24-hour window."""

    def __init__(
        self,
        state_path: Path,
        call_budget: int = DEFAULT_CALL_BUDGET,
        window: dt.timedelta = QUOTA_WINDOW,
        min_interval_seconds: float = DEFAULT_MIN_REQUEST_INTERVAL_SECONDS,
        clock: Callable[[], dt.datetime] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        if call_budget < 1 or call_budget > MAX_CALL_BUDGET:
            raise ValueError(
                f"Open API call budget must be between 1 and {MAX_CALL_BUDGET}."
            )

        if window.total_seconds() <= 0:
            raise ValueError("Open API quota window must be positive.")

        if min_interval_seconds < 0:
            raise ValueError("Open API minimum request interval cannot be negative.")

        self._state_path = state_path
        self._budget = call_budget
        self._window = window
        self._min_interval_seconds = min_interval_seconds
        self._clock = clock or (lambda: dt.datetime.now(dt.timezone.utc))
        self._sleep = sleep or time.sleep
        self._calls, self._blocked_until = self._load_state()

    @property
    def budget(self) -> int:
        return self._budget

    def consume(self) -> None:
        """Reserve one API call or raise QuotaExceededError before sending it."""
        now = self._now()
        self._prune(now)
        self._raise_if_limited(now)

        if self._calls and self._min_interval_seconds > 0:
            elapsed = (now - self._calls[-1]).total_seconds()
            if elapsed < self._min_interval_seconds:
                self._sleep(self._min_interval_seconds - elapsed)
                now = self._now()
                self._prune(now)

        self._raise_if_limited(now)
        self._calls.append(now)
        self._save()

    def block_until(self, when: dt.datetime) -> None:
        """Prevent any call until the given UTC instant (for example after HTTP 429)."""
        normalized = self._normalize_timestamp(when)

        if self._blocked_until is None or normalized > self._blocked_until:
            self._blocked_until = normalized
            self._save()

    def status(self) -> QuotaStatus:
        now = self._now()
        recent_calls = [call for call in self._calls if call > now - self._window]
        remaining = max(0, self._budget - len(recent_calls))
        resume_at = self._compute_resume_at(now, recent_calls)
        return QuotaStatus(
            used=len(recent_calls),
            budget=self._budget,
            remaining=remaining,
            resume_at=resume_at,
        )

    def _now(self) -> dt.datetime:
        return self._normalize_timestamp(self._clock())

    @staticmethod
    def _normalize_timestamp(value: dt.datetime) -> dt.datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=dt.timezone.utc)

        return value.astimezone(dt.timezone.utc)

    def _prune(self, now: dt.datetime) -> None:
        cutoff = now - self._window
        self._calls = [call for call in self._calls if call > cutoff]

    def _compute_resume_at(
        self,
        now: dt.datetime,
        recent_calls: list[dt.datetime],
    ) -> dt.datetime | None:
        resume_at: dt.datetime | None = None

        if self._blocked_until is not None and self._blocked_until > now:
            resume_at = self._blocked_until

        if len(recent_calls) >= self._budget and recent_calls:
            budget_reset = recent_calls[0] + self._window
            if resume_at is None or budget_reset > resume_at:
                resume_at = budget_reset

        return resume_at

    def _raise_if_limited(self, now: dt.datetime) -> None:
        resume_at = self._compute_resume_at(now, self._calls)

        if resume_at is None:
            return

        if self._blocked_until is not None and self._blocked_until > now:
            message = (
                "Radio France Open API is rate limited until "
                f"{resume_at.isoformat()}."
            )
        else:
            message = (
                "Radio France Open API call budget reached "
                f"({len(self._calls)}/{self._budget} calls in the last 24 hours); "
                f"next call allowed at {resume_at.isoformat()}."
            )

        raise QuotaExceededError(message, resume_at=resume_at)

    def _load_state(self) -> tuple[list[dt.datetime], dt.datetime | None]:
        if not self._state_path.exists():
            return [], None

        try:
            with self._state_path.open(encoding="utf-8") as state_file:
                raw_state: Any = json.load(state_file)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in quota state file {self._state_path}: {exc}"
            ) from exc

        if not isinstance(raw_state, dict) or not isinstance(
            raw_state.get("calls"), list
        ):
            raise ValueError(
                f"Quota state file {self._state_path} must contain an object "
                "with a 'calls' list."
            )

        calls = [
            self._parse_timestamp(value)
            for value in raw_state["calls"]
        ]
        calls.sort()

        blocked_until = None
        raw_blocked_until = raw_state.get("blocked_until")
        if raw_blocked_until is not None:
            blocked_until = self._parse_timestamp(raw_blocked_until)

        return calls, blocked_until

    def _parse_timestamp(self, value: Any) -> dt.datetime:
        if not isinstance(value, str):
            raise ValueError(
                f"Quota state file {self._state_path} contains an invalid timestamp."
            )

        try:
            parsed = dt.datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                f"Quota state file {self._state_path} contains an invalid timestamp."
            ) from exc

        return self._normalize_timestamp(parsed)

    def _save(self) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "calls": [call.isoformat() for call in self._calls],
            "blocked_until": (
                self._blocked_until.isoformat()
                if self._blocked_until is not None
                else None
            ),
        }
        temporary_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._state_path.parent,
                prefix=f".{self._state_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(payload, temporary_file, indent=2)
                temporary_file.write("\n")
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            temporary_path.replace(self._state_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
