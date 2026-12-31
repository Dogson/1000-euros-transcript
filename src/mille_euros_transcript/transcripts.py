from __future__ import annotations

import logging
from typing import Any
from urllib.parse import quote

import requests


TRANSCRIPT_URL_TEMPLATE = (
    "https://www.radiofrance.fr/transistor/aod/{source_id}/transcript"
)


class TranscriptFetchError(RuntimeError):
    """Raised when a Radio France transcript request fails or is invalid."""


def fetch_radiofrance_transcript(
    source_id: str,
    timeout_seconds: int,
) -> str | None:
    """Return the transcript text, or None when no transcript exists.

    Raises TranscriptFetchError when the request fails or the response is invalid.
    """
    transcript_url = TRANSCRIPT_URL_TEMPLATE.format(
        source_id=quote(source_id, safe=""),
    )

    try:
        response = requests.get(
            transcript_url,
            headers={"Accept": "application/json"},
            timeout=timeout_seconds,
        )
    except requests.RequestException as exc:
        raise TranscriptFetchError(
            f"Could not fetch Radio France transcript for episode {source_id}: {exc}"
        ) from exc

    if response.status_code == 404:
        logging.info(
            "No Radio France transcript available for episode %s.",
            source_id,
        )
        return None

    if response.status_code != 200:
        raise TranscriptFetchError(
            f"Radio France transcript request for episode {source_id} "
            f"returned HTTP {response.status_code}."
        )

    try:
        payload: Any = response.json()
    except ValueError as exc:
        raise TranscriptFetchError(
            f"Radio France transcript for episode {source_id} is not valid JSON."
        ) from exc

    transcript = payload.get("transcript") if isinstance(payload, dict) else None
    if not isinstance(transcript, list):
        raise TranscriptFetchError(
            f"Radio France transcript for episode {source_id} has an unexpected format."
        )

    segments: list[str] = []
    for segment in transcript:
        if not isinstance(segment, dict):
            continue

        text = segment.get("text")
        if isinstance(text, str) and text.strip():
            segments.append(text.strip())

    if not segments:
        logging.warning(
            "Radio France transcript for episode %s is empty.",
            source_id,
        )
        return None

    return " ".join(segments)
