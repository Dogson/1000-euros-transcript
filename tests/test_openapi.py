from __future__ import annotations

import datetime as dt
from email.utils import format_datetime
from typing import Any

import pytest
import requests

from mille_euros_transcript.openapi import (
    OPENAPI_URL,
    CatalogEpisode,
    OpenApiAuthError,
    OpenApiResponseError,
    RadioFranceOpenApiClient,
)
from mille_euros_transcript.quota import QuotaExceededError


NOW = dt.datetime(2026, 7, 25, 12, 0, tzinfo=dt.timezone.utc)


class FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        payload: Any = None,
        headers: dict[str, str] | None = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self.payload = payload
        self.headers = headers or {}
        self.text = text

    def json(self) -> Any:
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


class FakeSession:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> Any:
        self.calls.append({"url": url, **kwargs})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeQuota:
    def __init__(self, consume_error: Exception | None = None) -> None:
        self.consumed = 0
        self.blocked_until: dt.datetime | None = None
        self.consume_error = consume_error

    def consume(self) -> None:
        if self.consume_error is not None:
            raise self.consume_error
        self.consumed += 1

    def block_until(self, when: dt.datetime) -> None:
        self.blocked_until = when


def _timestamp(value: dt.datetime) -> int:
    return int(value.timestamp())


def _edge(
    episode_id: str,
    published_at: dt.datetime,
    *,
    cursor: str | None = None,
    title: str = "Episode title",
    audio_url: str | None = "https://example.com/audio.mp3",
    podcast_title: str = "Podcast title",
) -> dict[str, Any]:
    node: dict[str, Any] = {
        "id": episode_id,
        "title": title,
        "url": f"https://example.com/{episode_id}",
        "published_date": _timestamp(published_at),
    }
    if audio_url is not None or podcast_title:
        node["podcastEpisode"] = {
            "title": podcast_title,
            "url": audio_url,
            "playerUrl": "https://example.com/player",
        }
    edge: dict[str, Any] = {"node": node}
    if cursor is not None:
        edge["cursor"] = cursor
    return edge


def _payload(edges: list[dict[str, Any]]) -> dict[str, Any]:
    return {"data": {"diffusionsOfShowByUrl": {"edges": edges}}}


def _make_client(
    session: FakeSession,
    *,
    quota: FakeQuota | None = None,
    clock=None,
    sleep=None,
    max_attempts: int = 3,
) -> tuple[RadioFranceOpenApiClient, FakeQuota]:
    quota = quota or FakeQuota()
    client = RadioFranceOpenApiClient(
        api_key="secret-token",
        timeout_seconds=30,
        quota=quota,
        session=session,
        clock=clock or (lambda: NOW),
        sleep=sleep or (lambda seconds: None),
        max_attempts=max_attempts,
    )
    return client, quota


def test_iter_episodes_paginates_deduplicates_and_sends_token_header():
    first = dt.datetime(2026, 7, 25, 10, 45, tzinfo=dt.timezone.utc)
    second = dt.datetime(2026, 7, 24, 10, 45, tzinfo=dt.timezone.utc)
    third = dt.datetime(2026, 7, 23, 10, 45, tzinfo=dt.timezone.utc)
    session = FakeSession(
        [
            FakeResponse(
                payload=_payload(
                    [
                        _edge("uuid-1_5", first, cursor="cursor-1", title="First"),
                        _edge("uuid-2_5", second, cursor="cursor-2", title="Second"),
                    ]
                )
            ),
            FakeResponse(
                payload=_payload(
                    [
                        _edge("uuid-1_5", first, cursor="cursor-3"),
                        _edge("uuid-3_5", third, cursor="cursor-3", title="Third"),
                    ]
                )
            ),
            FakeResponse(payload=_payload([])),
        ]
    )
    client, quota = _make_client(session)

    episodes = list(
        client.iter_episodes("https://example.com/show", page_size=50)
    )

    assert [episode.source_id for episode in episodes] == [
        "uuid-1",
        "uuid-2",
        "uuid-3",
    ]
    assert [episode.diffusion_id for episode in episodes] == [
        "uuid-1_5",
        "uuid-2_5",
        "uuid-3_5",
    ]
    assert [episode.title for episode in episodes] == ["First", "Second", "Third"]
    assert episodes[0].published_at == first
    assert episodes[0].audio_url == "https://example.com/audio.mp3"
    assert len(session.calls) == 3
    assert [call["url"] for call in session.calls] == [OPENAPI_URL] * 3
    assert session.calls[0]["json"]["variables"] == {
        "url": "https://example.com/show",
        "first": 50,
        "after": None,
    }
    assert "diffusionsOfShowByUrl" in session.calls[0]["json"]["query"]
    assert session.calls[1]["json"]["variables"]["after"] == "cursor-2"
    assert session.calls[2]["json"]["variables"]["after"] == "cursor-3"
    assert session.calls[0]["headers"] == {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "x-token": "secret-token",
    }
    assert session.calls[0]["timeout"] == 30
    assert "secret-token" not in session.calls[0]["url"]
    assert quota.consumed == 3


def test_iter_episodes_stops_when_cursor_is_missing():
    session = FakeSession(
        [
            FakeResponse(
                payload=_payload(
                    [
                        _edge(
                            "uuid-1_5",
                            dt.datetime(2026, 7, 25, tzinfo=dt.timezone.utc),
                        )
                    ]
                )
            )
        ]
    )
    client, quota = _make_client(session)

    episodes = list(client.iter_episodes("https://example.com/show"))

    assert [episode.source_id for episode in episodes] == ["uuid-1"]
    assert len(session.calls) == 1
    assert quota.consumed == 1


def test_iter_episodes_stops_on_repeated_cursor():
    published_at = dt.datetime(2026, 7, 25, tzinfo=dt.timezone.utc)
    session = FakeSession(
        [
            FakeResponse(
                payload=_payload(
                    [_edge("uuid-1_5", published_at, cursor="same-cursor")]
                )
            ),
            FakeResponse(
                payload=_payload(
                    [_edge("uuid-2_5", published_at, cursor="same-cursor")]
                )
            ),
        ]
    )
    client, _ = _make_client(session)

    episodes = list(client.iter_episodes("https://example.com/show"))

    assert [episode.source_id for episode in episodes] == ["uuid-1", "uuid-2"]
    assert len(session.calls) == 2


def test_iter_episodes_parses_string_timestamp_and_falls_back_to_podcast_title():
    node = {
        "id": "episode-id_12",
        "title": "",
        "published_date": "1782900000",
        "podcastEpisode": {"title": "Podcast title", "url": "  "},
    }
    session = FakeSession(
        [
            FakeResponse(
                payload={
                    "data": {
                        "diffusionsOfShowByUrl": {
                            "edges": [{"node": node}],
                        }
                    }
                }
            )
        ]
    )
    client, _ = _make_client(session)

    episodes = list(client.iter_episodes("https://example.com/show"))

    assert len(episodes) == 1
    assert episodes[0].source_id == "episode-id"
    assert episodes[0].diffusion_id == "episode-id_12"
    assert episodes[0].title == "Podcast title"
    assert episodes[0].audio_url is None
    assert episodes[0].published_at == dt.datetime.fromtimestamp(
        1782900000, tz=dt.timezone.utc
    )


def test_iter_episodes_skips_invalid_nodes():
    valid = _edge(
        "valid_1",
        dt.datetime(2026, 7, 25, tzinfo=dt.timezone.utc),
    )
    missing_id = {"node": {"published_date": 1782900000}}
    invalid_date = {
        "node": {"id": "bad-date_1", "published_date": "not-a-date"},
    }
    session = FakeSession(
        [
            FakeResponse(
                payload=_payload([missing_id, invalid_date, valid])
            )
        ]
    )
    client, _ = _make_client(session)

    episodes = list(client.iter_episodes("https://example.com/show"))

    assert [episode.source_id for episode in episodes] == ["valid"]


@pytest.mark.parametrize(
    "published_at, expected_date",
    [
        (dt.datetime(2026, 7, 24, 22, 30, tzinfo=dt.timezone.utc), dt.date(2026, 7, 25)),
        (dt.datetime(2026, 12, 30, 23, 30, tzinfo=dt.timezone.utc), dt.date(2026, 12, 31)),
    ],
)
def test_catalog_episode_published_date_uses_paris_timezone(
    published_at, expected_date
):
    episode = CatalogEpisode(
        source_id="uuid",
        diffusion_id="uuid_1",
        title="Title",
        published_at=published_at,
        audio_url="https://example.com/audio.mp3",
    )

    assert episode.published_date == expected_date


def test_iter_episodes_rejects_missing_connection():
    session = FakeSession([FakeResponse(payload={"data": {}})])
    client, _ = _make_client(session)

    with pytest.raises(OpenApiResponseError, match="diffusionsOfShowByUrl"):
        list(client.iter_episodes("https://example.com/show"))


@pytest.mark.parametrize("page_size", [0, -1])
def test_iter_episodes_rejects_invalid_page_size(page_size):
    session = FakeSession([])
    client, _ = _make_client(session)

    with pytest.raises(ValueError, match="page size"):
        list(client.iter_episodes("https://example.com/show", page_size=page_size))


def test_client_rejects_empty_api_key():
    with pytest.raises(ValueError, match="API key"):
        RadioFranceOpenApiClient(
            api_key="   ",
            timeout_seconds=30,
            quota=FakeQuota(),
            session=FakeSession([]),
        )


def test_auth_error_is_not_retried_and_counts_as_a_call():
    session = FakeSession([FakeResponse(status_code=401, text="unauthorized")])
    client, quota = _make_client(session)

    with pytest.raises(OpenApiAuthError, match="RADIOFRANCE_API_KEY"):
        list(client.iter_episodes("https://example.com/show"))

    assert len(session.calls) == 1
    assert quota.consumed == 1


@pytest.mark.parametrize(
    "headers, expected_seconds",
    [
        ({"Retry-After": "120"}, 120),
        (
            {"Retry-After": format_datetime(NOW + dt.timedelta(seconds=90), usegmt=True)},
            90,
        ),
        ({}, 60),
    ],
)
def test_rate_limit_blocks_quota_and_raises_with_retry_after(
    headers, expected_seconds
):
    session = FakeSession([FakeResponse(status_code=429, headers=headers)])
    quota = FakeQuota()
    client, quota = _make_client(session, quota=quota, clock=lambda: NOW)

    with pytest.raises(QuotaExceededError) as error:
        list(client.iter_episodes("https://example.com/show"))

    expected = NOW + dt.timedelta(seconds=expected_seconds)
    assert error.value.resume_at == expected
    assert quota.blocked_until == expected
    assert quota.consumed == 1
    assert len(session.calls) == 1


def test_server_error_retries_then_succeeds_and_counts_each_attempt():
    sleeps: list[float] = []
    session = FakeSession(
        [
            FakeResponse(status_code=503),
            FakeResponse(
                payload=_payload(
                    [
                        _edge(
                            "uuid-1_5",
                            dt.datetime(2026, 7, 25, tzinfo=dt.timezone.utc),
                        )
                    ]
                )
            ),
        ]
    )
    client, quota = _make_client(
        session,
        sleep=sleeps.append,
    )

    episodes = list(client.iter_episodes("https://example.com/show"))

    assert [episode.source_id for episode in episodes] == ["uuid-1"]
    assert len(session.calls) == 2
    assert quota.consumed == 2
    assert len(sleeps) == 1
    assert 0.5 <= sleeps[0] <= 0.75


def test_server_error_exhausts_retries():
    sleeps: list[float] = []
    session = FakeSession(
        [FakeResponse(status_code=500), FakeResponse(status_code=502), FakeResponse(status_code=503)]
    )
    client, quota = _make_client(session, sleep=sleeps.append, max_attempts=3)

    with pytest.raises(OpenApiResponseError, match="HTTP 503"):
        list(client.iter_episodes("https://example.com/show"))

    assert len(session.calls) == 3
    assert quota.consumed == 3
    assert len(sleeps) == 2


def test_network_error_retries_then_succeeds():
    session = FakeSession(
        [
            requests.ConnectionError("network down"),
            FakeResponse(
                payload=_payload(
                    [
                        _edge(
                            "uuid-1_5",
                            dt.datetime(2026, 7, 25, tzinfo=dt.timezone.utc),
                        )
                    ]
                )
            ),
        ]
    )
    client, quota = _make_client(session, sleep=lambda seconds: None)

    episodes = list(client.iter_episodes("https://example.com/show"))

    assert [episode.source_id for episode in episodes] == ["uuid-1"]
    assert quota.consumed == 2


def test_network_error_exhausts_retries():
    session = FakeSession(
        [
            requests.ConnectionError("down 1"),
            requests.Timeout("down 2"),
        ]
    )
    client, quota = _make_client(
        session,
        sleep=lambda seconds: None,
        max_attempts=2,
    )

    with pytest.raises(OpenApiResponseError, match="request failed"):
        list(client.iter_episodes("https://example.com/show"))

    assert quota.consumed == 2


def test_quota_error_from_guard_stops_before_sending_request():
    session = FakeSession([])
    error = QuotaExceededError("budget reached", resume_at=NOW)
    quota = FakeQuota(consume_error=error)
    client, _ = _make_client(session, quota=quota)

    with pytest.raises(QuotaExceededError, match="budget reached"):
        list(client.iter_episodes("https://example.com/show"))

    assert session.calls == []


def test_graphql_errors_raise_response_error_without_retry():
    session = FakeSession(
        [
            FakeResponse(
                payload={
                    "errors": [
                        {"message": "Unknown show"},
                        {"message": "Second error"},
                    ]
                }
            )
        ]
    )
    client, quota = _make_client(session)

    with pytest.raises(OpenApiResponseError, match="Unknown show; Second error"):
        list(client.iter_episodes("https://example.com/show"))

    assert len(session.calls) == 1
    assert quota.consumed == 1


def test_invalid_json_response_raises_response_error():
    session = FakeSession([FakeResponse(payload=ValueError("bad json"))])
    client, _ = _make_client(session)

    with pytest.raises(OpenApiResponseError, match="invalid JSON"):
        list(client.iter_episodes("https://example.com/show"))


@pytest.mark.parametrize(
    "payload, message",
    [
        ([], "unexpected response"),
        ({}, "missing data"),
    ],
)
def test_invalid_response_shapes_raise_response_error(payload, message):
    session = FakeSession([FakeResponse(payload=payload)])
    client, _ = _make_client(session)

    with pytest.raises(OpenApiResponseError, match=message):
        list(client.iter_episodes("https://example.com/show"))


def test_other_http_error_includes_body_excerpt():
    session = FakeSession([FakeResponse(status_code=400, text="Bad request body")])
    client, _ = _make_client(session)

    with pytest.raises(OpenApiResponseError, match="HTTP 400: Bad request body"):
        list(client.iter_episodes("https://example.com/show"))
