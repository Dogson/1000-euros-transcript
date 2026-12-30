from __future__ import annotations

import logging
from typing import Any
from urllib.parse import quote

import requests


TRANSCRIPT_URL_TEMPLATE = (
    "https://www.radiofrance.fr/transistor/aod/{source_id}/transcript"
)


def fetch_radiofrance_transcript(
    source_id: str,
    timeout_seconds: int,
) -> str | None:
    """Return the Radio France transcript text when available, otherwise None."""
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
        logging.warning(
            "Could not fetch Radio France transcript for episode %s (%s); "
            "falling back to audio transcription.",
            source_id,
            exc,
        )
        return None

    if response.status_code == 404:
        logging.info(
            "No Radio France transcript available for episode %s; "
            "falling back to audio transcription.",
            source_id,
        )
        return None

    if response.status_code != 200:
        logging.warning(
            "Could not fetch Radio France transcript for episode %s (HTTP %s); "
            "falling back to audio transcription.",
            source_id,
            response.status_code,
        )
        return None

    try:
        payload: Any = response.json()
    except ValueError:
        logging.warning(
            "Radio France transcript for episode %s is not valid JSON; "
            "falling back to audio transcription.",
            source_id,
        )
        return None

    transcript = payload.get("transcript") if isinstance(payload, dict) else None
    if not isinstance(transcript, list):
        logging.warning(
            "Radio France transcript for episode %s has an unexpected format; "
            "falling back to audio transcription.",
            source_id,
        )
        return None

    segments: list[str] = []
    for segment in transcript:
        if not isinstance(segment, dict):
            continue

        text = segment.get("text")
        if isinstance(text, str) and text.strip():
            segments.append(text.strip())

    if not segments:
        logging.warning(
            "Radio France transcript for episode %s is empty; "
            "falling back to audio transcription.",
            source_id,
        )
        return None

    return " ".join(segments)
