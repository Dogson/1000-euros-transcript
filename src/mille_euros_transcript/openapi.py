from __future__ import annotations

import datetime as dt
import logging
import random
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any
from zoneinfo import ZoneInfo

import requests

from .quota import OpenApiQuotaGuard, QuotaExceededError


OPENAPI_URL = "https://openapi.radiofrance.fr/v1/graphql"
DEFAULT_PAGE_SIZE = 25
PARIS_TIMEZONE = ZoneInfo("Europe/Paris")
SOURCE_ID_SUFFIX_PATTERN = re.compile(r"_\d+$")
DEFAULT_MAX_ATTEMPTS = 5
RETRY_BASE_DELAY_SECONDS = 0.5
DEFAULT_RATE_LIMIT_BLOCK_SECONDS = 60.0

DIFFUSIONS_QUERY = """
query GetDiffusions($url: String!, $first: Int!, $after: String) {
  diffusionsOfShowByUrl(url: $url, first: $first, after: $after) {
    edges {
      cursor
      node {
        id
        title
        url
        published_date
        podcastEpisode {
          title
          url
          playerUrl
        }
      }
    }
  }
}
"""


class OpenApiError(RuntimeError):
    """Base error for Radio France Open API failures."""


class OpenApiAuthError(OpenApiError):
    """Raised when the Radio France Open API rejects the API key."""


class OpenApiResponseError(OpenApiError):
    """Raised when the Radio France Open API returns an invalid response."""


@dataclass(frozen=True)
class CatalogEpisode:
    source_id: str
    diffusion_id: str
    title: str
    published_at: dt.datetime
    audio_url: str | None

    @property
    def published_date(self) -> dt.date:
        return self.published_at.astimezone(PARIS_TIMEZONE).date()


def _parse_published_at(value: Any) -> dt.datetime | None:
    if isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        timestamp = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None

        try:
            timestamp = float(stripped)
        except ValueError:
            try:
                parsed = dt.datetime.fromisoformat(stripped.replace("Z", "+00:00"))
            except ValueError:
                return None

            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt.timezone.utc)

            return parsed.astimezone(dt.timezone.utc)
    else:
        return None

    try:
        return dt.datetime.fromtimestamp(timestamp, tz=dt.timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def _parse_episode(node: Any) -> CatalogEpisode | None:
    if not isinstance(node, dict):
        return None

    raw_id = node.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        logging.warning("Skipping Radio France episode without an id.")
        return None

    diffusion_id = raw_id.strip()
    source_id = SOURCE_ID_SUFFIX_PATTERN.sub("", diffusion_id)
    published_at = _parse_published_at(node.get("published_date"))
    if published_at is None:
        logging.warning(
            "Skipping Radio France episode %s with an invalid publication date.",
            diffusion_id,
        )
        return None

    podcast_episode = node.get("podcastEpisode")
    if not isinstance(podcast_episode, dict):
        podcast_episode = {}

    raw_audio_url = podcast_episode.get("url")
    audio_url = (
        raw_audio_url.strip()
        if isinstance(raw_audio_url, str) and raw_audio_url.strip()
        else None
    )

    raw_title = node.get("title") or podcast_episode.get("title") or ""
    title = raw_title.strip() if isinstance(raw_title, str) else ""

    return CatalogEpisode(
        source_id=source_id,
        diffusion_id=diffusion_id,
        title=title,
        published_at=published_at,
        audio_url=audio_url,
    )


def _parse_retry_after(value: str | None, now: dt.datetime) -> float | None:
    if not value:
        return None

    try:
        return max(0.0, float(value))
    except ValueError:
        pass

    try:
        retry_at = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None

    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=dt.timezone.utc)

    return max(0.0, (retry_at - now).total_seconds())


def _get_header(response: Any, name: str) -> str | None:
    headers = getattr(response, "headers", None)
    if not headers:
        return None

    value = headers.get(name)
    if value is None:
        value = headers.get(name.lower())

    return str(value) if value is not None else None


class RadioFranceOpenApiClient:
    def __init__(
        self,
        api_key: str,
        timeout_seconds: int,
        quota: OpenApiQuotaGuard,
        session: requests.Session | None = None,
        url: str = OPENAPI_URL,
        clock: Callable[[], dt.datetime] | None = None,
        sleep: Callable[[float], None] | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Radio France Open API key must not be empty.")

        if max_attempts < 1:
            raise ValueError("Open API maximum attempts must be positive.")

        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._quota = quota
        self._session = session or requests.Session()
        self._url = url
        self._clock = clock or (lambda: dt.datetime.now(dt.timezone.utc))
        self._sleep = sleep or time.sleep
        self._max_attempts = max_attempts

    def iter_episodes(
        self,
        show_url: str,
        page_size: int = DEFAULT_PAGE_SIZE,
    ) -> Iterator[CatalogEpisode]:
        if page_size < 1:
            raise ValueError("Open API page size must be positive.")

        after: str | None = None
        seen_cursors: set[str] = set()
        seen_source_ids: set[str] = set()

        while True:
            variables = {
                "url": show_url,
                "first": page_size,
                "after": after,
            }
            data = self._execute(DIFFUSIONS_QUERY, variables)
            connection = data.get("diffusionsOfShowByUrl")
            if not isinstance(connection, dict):
                raise OpenApiResponseError(
                    "Radio France Open API response is missing diffusionsOfShowByUrl; "
                    "check radiofrance_show_url."
                )

            edges = connection.get("edges")
            if not isinstance(edges, list) or not edges:
                return

            next_cursor: str | None = None
            for edge in edges:
                if not isinstance(edge, dict):
                    continue

                cursor_value = edge.get("cursor")
                if isinstance(cursor_value, str) and cursor_value:
                    next_cursor = cursor_value

                episode = _parse_episode(edge.get("node"))
                if episode is None or episode.source_id in seen_source_ids:
                    continue

                seen_source_ids.add(episode.source_id)
                yield episode

            if (
                not next_cursor
                or next_cursor == after
                or next_cursor in seen_cursors
            ):
                return

            seen_cursors.add(next_cursor)
            after = next_cursor

    def _execute(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        request_payload = {"query": query, "variables": variables}
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "x-token": self._api_key,
        }

        for attempt in range(1, self._max_attempts + 1):
            self._quota.consume()

            try:
                response = self._session.post(
                    self._url,
                    json=request_payload,
                    headers=headers,
                    timeout=self._timeout_seconds,
                )
            except requests.RequestException as exc:
                if attempt < self._max_attempts:
                    delay = self._retry_delay(attempt)
                    logging.warning(
                        "Radio France Open API request failed (%s); retrying in %.2fs "
                        "(attempt %d/%d).",
                        exc,
                        delay,
                        attempt + 1,
                        self._max_attempts,
                    )
                    self._sleep(delay)
                    continue

                raise OpenApiResponseError(
                    f"Radio France Open API request failed: {exc}"
                ) from exc

            status_code = response.status_code

            if status_code in (401, 403):
                raise OpenApiAuthError(
                    "Radio France Open API rejected the API key "
                    f"(HTTP {status_code}). Check RADIOFRANCE_API_KEY."
                )

            if status_code == 429:
                now = self._clock()
                retry_after = _parse_retry_after(
                    _get_header(response, "Retry-After"),
                    now,
                )
                delay = (
                    retry_after
                    if retry_after is not None
                    else DEFAULT_RATE_LIMIT_BLOCK_SECONDS
                )
                resume_at = now + dt.timedelta(seconds=delay)
                self._quota.block_until(resume_at)
                raise QuotaExceededError(
                    "Radio France Open API rate limit reached; "
                    f"next call allowed at {resume_at.isoformat()}.",
                    resume_at=resume_at,
                )

            if 500 <= status_code < 600:
                if attempt < self._max_attempts:
                    delay = self._retry_delay(attempt)
                    logging.warning(
                        "Radio France Open API returned HTTP %d; retrying in %.2fs "
                        "(attempt %d/%d).",
                        status_code,
                        delay,
                        attempt + 1,
                        self._max_attempts,
                    )
                    self._sleep(delay)
                    continue

                raise OpenApiResponseError(
                    f"Radio France Open API returned HTTP {status_code}."
                )

            if status_code != 200:
                body_excerpt = str(getattr(response, "text", "") or "")[:200]
                message = f"Radio France Open API returned HTTP {status_code}"
                if body_excerpt:
                    message = f"{message}: {body_excerpt}"
                raise OpenApiResponseError(message)

            try:
                payload = response.json()
            except ValueError as exc:
                raise OpenApiResponseError(
                    "Radio France Open API returned invalid JSON."
                ) from exc

            if not isinstance(payload, dict):
                raise OpenApiResponseError(
                    "Radio France Open API returned an unexpected response."
                )

            errors = payload.get("errors")
            if errors:
                messages: list[str] = []
                if isinstance(errors, list):
                    for error in errors:
                        if isinstance(error, dict) and error.get("message"):
                            messages.append(str(error["message"]))

                details = "; ".join(messages) if messages else str(errors)
                raise OpenApiResponseError(
                    f"Radio France Open API GraphQL error: {details}"
                )

            data = payload.get("data")
            if not isinstance(data, dict):
                raise OpenApiResponseError(
                    "Radio France Open API response is missing data."
                )

            return data

        raise OpenApiResponseError("Radio France Open API request failed.")

    @staticmethod
    def _retry_delay(attempt: int) -> float:
        return (
            RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
            + random.uniform(0.0, 0.25)
        )
