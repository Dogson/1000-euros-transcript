from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from mille_euros_transcript.extraction import extract_questions_and_answers


class FakeChatCompletions:
    def __init__(self) -> None:
        self.create_kwargs: dict[str, Any] | None = None

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.create_kwargs = kwargs
        content = json.dumps(
            {
                "questions": [
                    {
                        "question": "Question ?",
                        "type": "Super Banco",
                        "answer": "Réponse.",
                    }
                ]
            }
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class FakeOpenAIClient:
    def __init__(self) -> None:
        self.completions = FakeChatCompletions()
        self.chat = SimpleNamespace(completions=self.completions)


def test_extraction_prompt_requires_processing_all_game_stages():
    client = FakeOpenAIClient()

    result = extract_questions_and_answers(
        "Transcription complète.",
        "gpt-5-mini",
        ["Bleu", "Blanche", "Rouge", "Banco", "Super Banco"],
        client,
    )

    assert result["questions"][0]["type"] == "Super Banco"
    assert client.completions.create_kwargs is not None
    system_prompt = client.completions.create_kwargs["messages"][0]["content"]
    assert "entire transcription through to the end" in system_prompt
    assert "Banco and Super Banco" in system_prompt


def test_extraction_prompt_distinguishes_repeated_questions_from_repechage():
    client = FakeOpenAIClient()

    extract_questions_and_answers(
        "Une question rouge est posée, puis reposée après les six questions.",
        "gpt-5-mini",
        ["Bleu", "Blanche", "Rouge", "Repêchage", "Banco", "Super Banco"],
        client,
    )

    assert client.completions.create_kwargs is not None
    system_prompt = client.completions.create_kwargs["messages"][0]["content"]
    assert "second attempt at the same question" in system_prompt
    assert "never a Repêchage" in system_prompt
    assert "answered exactly five of the six main-round questions correctly" in system_prompt
    assert "at most one Repêchage" in system_prompt
    assert "no question appears more than once" in system_prompt
    assert "retain only the answer ultimately confirmed as correct by the host" in system_prompt
