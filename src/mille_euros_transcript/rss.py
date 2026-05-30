from __future__ import annotations

import datetime as dt
from email.utils import parsedate_to_datetime
from typing import Any

import feedparser


def load_feed(rss_url: str) -> Any:
    feed = feedparser.parse(rss_url)

    if getattr(feed, "bozo", False):
        raise ValueError(f"RSS feed parsing failed: {feed.bozo_exception}")

    return feed


def get_latest_entry(feed: Any) -> Any:
    if not feed.entries:
        raise ValueError("No entries found in the RSS feed.")

    return feed.entries[0]


def get_entry_published_at(entry: Any) -> dt.datetime:
    if not getattr(entry, "published", None):
        raise ValueError("RSS entry does not contain a published date.")

    published_at = parsedate_to_datetime(entry.published)

    if published_at.tzinfo is None:
        return published_at.replace(tzinfo=dt.timezone.utc)

    return published_at


def get_entry_audio_url(entry: Any) -> str:
    if not getattr(entry, "enclosures", None):
        raise ValueError("RSS entry does not contain an audio enclosure.")

    audio_url = getattr(entry.enclosures[0], "href", None)

    if not audio_url:
        raise ValueError("RSS entry audio enclosure does not contain an URL.")

    return str(audio_url)
