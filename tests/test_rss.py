from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import pytest

from mille_euros_transcript.rss import (
    get_entry_audio_url,
    get_entry_published_at,
    get_latest_entry,
)


def test_get_latest_entry_returns_first_entry():
    first_entry = SimpleNamespace(title="First")
    feed = SimpleNamespace(entries=[first_entry, SimpleNamespace(title="Second")])

    assert get_latest_entry(feed) is first_entry


def test_get_latest_entry_rejects_empty_feed():
    feed = SimpleNamespace(entries=[])

    with pytest.raises(ValueError, match="No entries"):
        get_latest_entry(feed)


def test_get_entry_published_at_parses_timezone():
    entry = SimpleNamespace(published="Wed, 29 May 2024 10:00:00 +0200")

    published_at = get_entry_published_at(entry)

    assert published_at == dt.datetime(2024, 5, 29, 10, 0, tzinfo=dt.timezone(dt.timedelta(hours=2)))


def test_get_entry_audio_url_returns_first_enclosure_url():
    entry = SimpleNamespace(enclosures=[SimpleNamespace(href="https://example.com/audio.mp3")])

    assert get_entry_audio_url(entry) == "https://example.com/audio.mp3"
