from __future__ import annotations

import datetime as dt
from typing import Any

from mille_euros_transcript.config import NotionProperties
from mille_euros_transcript.notion import get_latest_database_entry, send_questions_to_notion


class FakeDataSources:
    def __init__(self) -> None:
        self.query_kwargs: dict[str, Any] | None = None

    def query(self, **kwargs: Any) -> dict[str, Any]:
        self.query_kwargs = kwargs

        return {"results": [{"id": "page"}]}


class FakeDatabases:
    def __init__(self) -> None:
        self.query_kwargs: dict[str, Any] | None = None

    def query(self, **kwargs: Any) -> dict[str, Any]:
        self.query_kwargs = kwargs

        return {"results": [{"id": "page"}]}


class FakePages:
    def __init__(self) -> None:
        self.created_pages: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> None:
        self.created_pages.append(kwargs)


class NewNotionClient:
    def __init__(self) -> None:
        self.data_sources = FakeDataSources()
        self.pages = FakePages()


class LegacyNotionClient:
    def __init__(self) -> None:
        self.databases = FakeDatabases()
        self.pages = FakePages()


def test_get_latest_database_entry_uses_data_source_api_when_available():
    client = NewNotionClient()

    entry = get_latest_database_entry(client, "data-source-id", NotionProperties())

    assert entry == {"id": "page"}
    assert client.data_sources.query_kwargs is not None
    assert client.data_sources.query_kwargs["data_source_id"] == "data-source-id"


def test_get_latest_database_entry_supports_legacy_database_api():
    client = LegacyNotionClient()

    entry = get_latest_database_entry(client, "database-id", NotionProperties())

    assert entry == {"id": "page"}
    assert client.databases.query_kwargs is not None
    assert client.databases.query_kwargs["database_id"] == "database-id"


def test_send_questions_to_notion_uses_data_source_parent_when_available():
    client = NewNotionClient()

    send_questions_to_notion(
        client,
        "data-source-id",
        {"questions": [{"question": "Question?", "answer": "Answer.", "type": "Banco"}]},
        "Episode",
        dt.datetime(2026, 6, 26, tzinfo=dt.timezone.utc),
        NotionProperties(),
    )

    assert client.pages.created_pages[0]["parent"] == {"data_source_id": "data-source-id"}


def test_send_questions_to_notion_supports_legacy_database_parent():
    client = LegacyNotionClient()

    send_questions_to_notion(
        client,
        "database-id",
        {"questions": [{"question": "Question?", "answer": "Answer.", "type": "Banco"}]},
        "Episode",
        dt.datetime(2026, 6, 26, tzinfo=dt.timezone.utc),
        NotionProperties(),
    )

    assert client.pages.created_pages[0]["parent"] == {"database_id": "database-id"}
