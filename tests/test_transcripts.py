from __future__ import annotations

from typing import Any

import pytest
import requests

import mille_euros_transcript.transcripts as transcripts_module
from mille_euros_transcript.transcripts import (
    TranscriptFetchError,
    fetch_radiofrance_transcript,
)


class FakeResponse:
    def __init__(self, status_code: int = 200, payload: Any = None) -> None:
        self.status_code = status_code
        self.payload = payload

    def json(self) -> Any:
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


def test_fetch_transcript_joins_segments_and_sends_accept_header(monkeypatch):
    response = FakeResponse(
        payload={
            "transcript": [
                {"start": 1.0, "end": 2.0, "text": " Bonjour "},
                {"start": 2.0, "end": 3.0, "text": "  "},
                "invalid segment",
                {"start": 3.0, "end": 4.0, "text": "Monde"},
            ]
        }
    )
    calls: list[dict[str, Any]] = []

    def fake_get(url: str, **kwargs: Any) -> FakeResponse:
        calls.append({"url": url, **kwargs})
        return response

    monkeypatch.setattr(transcripts_module.requests, "get", fake_get)

    text = fetch_radiofrance_transcript("abc-123", timeout_seconds=30)

    assert text == "Bonjour Monde"
    assert calls == [
        {
            "url": "https://www.radiofrance.fr/transistor/aod/abc-123/transcript",
            "headers": {"Accept": "application/json"},
            "timeout": 30,
        }
    ]


def test_fetch_transcript_escapes_source_id(monkeypatch):
    calls: list[str] = []

    def fake_get(url: str, **kwargs: Any) -> FakeResponse:
        calls.append(url)
        return FakeResponse(status_code=404)

    monkeypatch.setattr(transcripts_module.requests, "get", fake_get)

    assert fetch_radiofrance_transcript("a/b", timeout_seconds=5) is None
    assert calls == [
        "https://www.radiofrance.fr/transistor/aod/a%2Fb/transcript"
    ]


def test_fetch_transcript_returns_none_when_unavailable(monkeypatch):
    monkeypatch.setattr(
        transcripts_module.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(status_code=404),
    )

    assert fetch_radiofrance_transcript("abc", timeout_seconds=5) is None


def test_fetch_transcript_raises_on_http_error(monkeypatch):
    monkeypatch.setattr(
        transcripts_module.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(status_code=503),
    )

    with pytest.raises(TranscriptFetchError, match="HTTP 503"):
        fetch_radiofrance_transcript("abc", timeout_seconds=5)


def test_fetch_transcript_raises_on_request_exception(monkeypatch):
    def fail_get(*args: Any, **kwargs: Any) -> FakeResponse:
        raise requests.ConnectionError("network down")

    monkeypatch.setattr(transcripts_module.requests, "get", fail_get)

    with pytest.raises(TranscriptFetchError, match="network down"):
        fetch_radiofrance_transcript("abc", timeout_seconds=5)


@pytest.mark.parametrize(
    "payload",
    [
        {"transcript": []},
        {"transcript": [{"text": "   "}]},
    ],
)
def test_fetch_transcript_returns_none_for_empty_transcripts(monkeypatch, payload):
    monkeypatch.setattr(
        transcripts_module.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(payload=payload),
    )

    assert fetch_radiofrance_transcript("abc", timeout_seconds=5) is None


@pytest.mark.parametrize(
    "payload",
    [
        ValueError("invalid json"),
        None,
        [],
        {},
        {"transcript": "not-a-list"},
    ],
)
def test_fetch_transcript_raises_for_invalid_payloads(monkeypatch, payload):
    monkeypatch.setattr(
        transcripts_module.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(payload=payload),
    )

    with pytest.raises(TranscriptFetchError):
        fetch_radiofrance_transcript("abc", timeout_seconds=5)
