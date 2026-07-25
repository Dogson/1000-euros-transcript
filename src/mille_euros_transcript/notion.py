from __future__ import annotations

import datetime as dt
import logging
from typing import Any

from notion_client import Client

from .config import NotionProperties


def create_notion_client(notion_token: str) -> Client:
    return Client(auth=notion_token)


def get_latest_database_entry(client: Client, data_source_id: str, properties: NotionProperties) -> Any | None:
    response = _query_data_source(
        client,
        data_source_id=data_source_id,
        sorts=[{"property": properties.date, "direction": "descending"}],
        page_size=1,
    )

    results = response.get("results", [])

    if not results:
        logging.info("No entries found in the Notion database.")
        return None

    return results[0]


def get_entry_date(entry: Any, properties: NotionProperties) -> dt.date | None:
    notion_date = entry["properties"].get(properties.date, {}).get("date", {})
    start_date = notion_date.get("start")

    if not start_date:
        return None

    return dt.date.fromisoformat(start_date[:10])


def send_questions_to_notion(
    client: Client,
    data_source_id: str,
    extracted_data: dict[str, Any],
    location: str,
    published_at: dt.datetime,
    properties: NotionProperties,
) -> None:
    created_page_ids: list[str] = []

    try:
        for item in extracted_data["questions"]:
            created_page = client.pages.create(
                parent=_page_parent(client, data_source_id),
                properties={
                    properties.location: {
                        "title": [{"text": {"content": location}}],
                    },
                    properties.date: {
                        "date": {"start": published_at.date().isoformat()},
                    },
                    properties.question: {
                        "rich_text": [{"text": {"content": item["question"]}}],
                    },
                    properties.answer: {
                        "rich_text": [{"text": {"content": item["answer"]}}],
                    },
                    properties.question_type: {
                        "select": {"name": item["type"]},
                    },
                    properties.already_asked: {
                        "checkbox": False,
                    },
                },
            )
            created_page_ids.append(_get_created_page_id(created_page))
    except Exception:
        logging.exception(
            "Notion synchronization failed after creating %s page(s). Rolling them back.",
            len(created_page_ids),
        )
        _archive_pages(client, created_page_ids)
        raise

    logging.info("Sent %s questions to Notion.", len(extracted_data["questions"]))


def _get_created_page_id(created_page: Any) -> str:
    page_id = created_page.get("id") if isinstance(created_page, dict) else None

    if not isinstance(page_id, str) or not page_id:
        raise ValueError("Notion did not return an ID for the created page.")

    return page_id


def _archive_pages(client: Client, page_ids: list[str]) -> None:
    for page_id in reversed(page_ids):
        try:
            client.pages.update(page_id=page_id, archived=True)
        except Exception:
            logging.exception("Failed to roll back Notion page %s.", page_id)


def _query_data_source(client: Client, data_source_id: str, **kwargs: Any) -> Any:
    if _supports_data_source_api(client):
        return client.data_sources.query(data_source_id=data_source_id, **kwargs)

    return client.databases.query(database_id=data_source_id, **kwargs)


def _page_parent(client: Client, data_source_id: str) -> dict[str, str]:
    if _supports_data_source_api(client):
        return {"data_source_id": data_source_id}

    return {"database_id": data_source_id}


def _supports_data_source_api(client: Client) -> bool:
    return hasattr(client, "data_sources") and hasattr(client.data_sources, "query")
