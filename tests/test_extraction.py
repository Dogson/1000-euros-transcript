from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any

import pytest

from mille_euros_transcript.extraction import (
    APPLICATION_USER_AGENT,
    OPENCODE_GO_BASE_URL,
    SESSION_HEADER,
    create_opencode_go_client,
    extract_questions_and_answers,
    generate_session_id,
)


VALID_PAYLOAD = {
    "questions": [
        {
            "question": "Question ?",
            "type": "Super Banco",
            "answer": "Réponse.",
        }
    ]
}


class FakeChatCompletions:
    def __init__(self, content: str | list[str] | None = None) -> None:
        if isinstance(content, list):
            self._contents = list(content)
        elif content is None:
            self._contents = [json.dumps(VALID_PAYLOAD, ensure_ascii=False)]
        else:
            self._contents = [content]
        self.create_kwargs: dict[str, Any] | None = None
        self.create_calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.create_kwargs = kwargs
        self.create_calls.append(kwargs)
        content = (
            self._contents.pop(0)
            if len(self._contents) > 1
            else self._contents[0]
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class FakeOpenAIClient:
    def __init__(self, content: str | list[str] | None = None) -> None:
        self.completions = FakeChatCompletions(content)
        self.chat = SimpleNamespace(completions=self.completions)


def test_extraction_prompt_requires_processing_all_game_stages():
    client = FakeOpenAIClient()

    result = extract_questions_and_answers(
        "Transcription complète.",
        "deepseek-v4.1-flash",
        ["Bleu", "Blanche", "Rouge", "Banco", "Super Banco"],
        client,
    )

    assert result["questions"][0]["type"] == "Super Banco"
    assert client.completions.create_kwargs is not None
    system_prompt = client.completions.create_kwargs["messages"][0]["content"]
    assert "entire transcription through to the end" in system_prompt
    assert "Banco and Super Banco" in system_prompt


def test_extraction_prompt_ignores_repechage_questions():
    client = FakeOpenAIClient()

    extract_questions_and_answers(
        "Une question rouge est posée, puis reposée après les six questions.",
        "deepseek-v4.1-flash",
        ["Bleu", "Blanche", "Rouge", "Repêchage", "Banco", "Super Banco"],
        client,
    )

    assert client.completions.create_kwargs is not None
    system_prompt = client.completions.create_kwargs["messages"][0]["content"]
    assert "second attempt at the same question" in system_prompt
    assert "Ignore every Repêchage question completely" in system_prompt
    assert "never include it in the output" in system_prompt
    assert "never relabel it as Bleu, Blanche, or Rouge" in system_prompt
    assert "no Repêchage question is included" in system_prompt
    assert "no question appears more than once" in system_prompt
    assert "retain only the answer ultimately confirmed as correct by the host" in system_prompt


def test_extraction_drops_repechage_questions():
    content = json.dumps(
        {
            "questions": [
                {
                    "question": "Question de repêchage ?",
                    "answer": "Réponse de repêchage.",
                    "type": "Repêchage",
                },
                {
                    "question": "Question ?",
                    "answer": "Réponse.",
                    "type": "Bleu",
                },
            ]
        },
        ensure_ascii=False,
    )
    client = FakeOpenAIClient(content)

    result = extract_questions_and_answers(
        "Transcription.",
        "deepseek-v4.1-flash",
        ["Bleu", "Blanche", "Rouge", "Repêchage", "Banco", "Super Banco"],
        client,
    )

    assert result == {
        "questions": [
            {"question": "Question ?", "answer": "Réponse.", "type": "Bleu"}
        ]
    }
    assert len(client.completions.create_calls) == 1


def test_extraction_uses_model_and_generates_session_header():
    client = FakeOpenAIClient()

    extract_questions_and_answers(
        "Transcription.",
        "deepseek-v4.1-flash",
        ["Bleu", "Blanche", "Rouge", "Super Banco"],
        client,
    )

    assert client.completions.create_kwargs is not None
    assert client.completions.create_kwargs["model"] == "deepseek-v4.1-flash"
    headers = client.completions.create_kwargs["extra_headers"]
    assert set(headers) == {SESSION_HEADER}
    assert re.fullmatch(r"ses_[0-9a-f]{32}", headers[SESSION_HEADER])


def test_extraction_uses_provided_session_id():
    client = FakeOpenAIClient()

    extract_questions_and_answers(
        "Transcription.",
        "deepseek-v4.1-flash",
        ["Bleu", "Blanche", "Rouge", "Super Banco"],
        client,
        session_id="ses_existing",
    )

    assert client.completions.create_kwargs is not None
    assert client.completions.create_kwargs["extra_headers"] == {
        SESSION_HEADER: "ses_existing"
    }


def test_generate_session_id_returns_unique_go_session_ids():
    first = generate_session_id()
    second = generate_session_id()

    assert first != second
    assert re.fullmatch(r"ses_[0-9a-f]{32}", first)
    assert re.fullmatch(r"ses_[0-9a-f]{32}", second)


def test_create_opencode_go_client_uses_go_endpoint_and_identifies_application():
    client = create_opencode_go_client("oc_sk_test", timeout_seconds=123)

    try:
        assert str(client.base_url).rstrip("/") == OPENCODE_GO_BASE_URL
        assert client.api_key == "oc_sk_test"
        headers = {
            key.lower(): value for key, value in client.default_headers.items()
        }
        assert headers["user-agent"] == APPLICATION_USER_AGENT
        assert APPLICATION_USER_AGENT.startswith("mille-euros-transcript/")
        assert client.timeout == 123
    finally:
        client.close()


def test_extraction_accepts_json_wrapped_in_markdown_code_fence():
    content = f"```json\n{json.dumps(VALID_PAYLOAD, ensure_ascii=False)}\n```"
    client = FakeOpenAIClient(content)

    result = extract_questions_and_answers(
        "Transcription.",
        "deepseek-v4.1-flash",
        ["Super Banco"],
        client,
    )

    assert result == VALID_PAYLOAD


def test_extraction_rejects_empty_response():
    client = FakeOpenAIClient("  ")

    with pytest.raises(ValueError, match="empty extraction response"):
        extract_questions_and_answers(
            "Transcription.",
            "deepseek-v4.1-flash",
            ["Bleu"],
            client,
        )


def test_extraction_rejects_invalid_json():
    client = FakeOpenAIClient("not json")

    with pytest.raises(ValueError, match="invalid JSON"):
        extract_questions_and_answers(
            "Transcription.",
            "deepseek-v4.1-flash",
            ["Bleu"],
            client,
        )


def test_extraction_rejects_unsupported_question_type():
    content = json.dumps(
        {
            "questions": [
                {"question": "Question ?", "answer": "Réponse.", "type": "Inconnu"}
            ]
        },
        ensure_ascii=False,
    )
    client = FakeOpenAIClient(content)

    with pytest.raises(ValueError, match="unsupported type"):
        extract_questions_and_answers(
            "Transcription.",
            "deepseek-v4.1-flash",
            ["Bleu", "Blanche"],
            client,
        )


def test_extraction_rejects_missing_required_field():
    content = json.dumps(
        {"questions": [{"question": "Question ?", "type": "Bleu"}]},
        ensure_ascii=False,
    )
    client = FakeOpenAIClient(content)

    with pytest.raises(ValueError, match="non-empty"):
        extract_questions_and_answers(
            "Transcription.",
            "deepseek-v4.1-flash",
            ["Bleu"],
            client,
        )


def test_extraction_schema_and_prompt_require_non_empty_fields():
    client = FakeOpenAIClient()

    extract_questions_and_answers(
        "Transcription.",
        "deepseek-v4.1-flash",
        ["Bleu", "Super Banco"],
        client,
    )

    assert client.completions.create_kwargs is not None
    system_prompt = client.completions.create_kwargs["messages"][0]["content"]
    assert "non-empty 'question', 'answer', and 'type' string" in system_prompt
    assert "never emit empty strings" in system_prompt

    schema = client.completions.create_kwargs["response_format"]["json_schema"][
        "schema"
    ]
    properties = schema["properties"]["questions"]["items"]["properties"]
    assert properties["question"]["minLength"] == 1
    assert properties["answer"]["minLength"] == 1


def test_extraction_repairs_invalid_response_with_one_retry():
    invalid_content = json.dumps(
        {
            "questions": [
                {"question": "Question ?", "type": "Super Banco", "answer": ""}
            ]
        },
        ensure_ascii=False,
    )
    valid_content = json.dumps(VALID_PAYLOAD, ensure_ascii=False)
    client = FakeOpenAIClient([invalid_content, valid_content])

    result = extract_questions_and_answers(
        "Transcription.",
        "deepseek-v4.1-flash",
        ["Bleu", "Super Banco"],
        client,
    )

    assert result == VALID_PAYLOAD
    assert len(client.completions.create_calls) == 2
    first_call, repair_call = client.completions.create_calls
    assert repair_call["model"] == "deepseek-v4.1-flash"
    assert repair_call["response_format"] == first_call["response_format"]
    first_session = first_call["extra_headers"][SESSION_HEADER]
    repair_session = repair_call["extra_headers"][SESSION_HEADER]
    assert re.fullmatch(r"ses_[0-9a-f]{32}", first_session)
    assert re.fullmatch(r"ses_[0-9a-f]{32}", repair_session)
    assert repair_session != first_session
    assert [message["role"] for message in repair_call["messages"]] == [
        "system",
        "user",
        "user",
    ]
    repair_prompt = repair_call["messages"][2]["content"]
    assert "index 0" in repair_prompt
    assert "answer=''" in repair_prompt
    assert "complete JSON object" in repair_prompt
    assert invalid_content not in json.dumps(repair_call["messages"])


def test_extraction_reports_details_after_failed_repair_retry():
    invalid_content = json.dumps(
        {
            "questions": [
                {"question": "Question ?", "type": "Bleu", "answer": ""}
            ]
        },
        ensure_ascii=False,
    )
    client = FakeOpenAIClient([invalid_content, invalid_content])

    with pytest.raises(ValueError) as exc_info:
        extract_questions_and_answers(
            "Transcription.",
            "deepseek-v4.1-flash",
            ["Bleu"],
            client,
        )

    message = str(exc_info.value)
    assert "after repair retry" in message
    assert "index 0" in message
    assert "answer=''" in message
    assert "initial error" in message
    assert len(client.completions.create_calls) == 2
