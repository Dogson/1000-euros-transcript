from __future__ import annotations

import json
import logging
import os
import re
import uuid
from typing import Any

from openai import OpenAI

from . import __version__

OPENCODE_GO_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
SESSION_HEADER = "x-opencode-session"
SESSION_ID_PREFIX = "ses_"
APPLICATION_USER_AGENT = f"mille-euros-transcript/{__version__}"
_JSON_CODE_FENCE_RE = re.compile(
    r"^```(?:json)?\s*(.*?)\s*```$",
    re.DOTALL | re.IGNORECASE,
)


def generate_session_id() -> str:
    return f"{SESSION_ID_PREFIX}{uuid.uuid4().hex}"


def create_opencode_go_client(
    api_key: str,
    *,
    timeout_seconds: float | None = None,
) -> OpenAI:
    client_kwargs: dict[str, Any] = {
        "api_key": api_key,
        "base_url": OPENCODE_GO_BASE_URL,
        "default_headers": {"User-Agent": APPLICATION_USER_AGENT},
    }

    if timeout_seconds is not None:
        client_kwargs["timeout"] = timeout_seconds

    return OpenAI(**client_kwargs)


def extract_questions_and_answers(
    transcription: str,
    model: str,
    question_types: list[str],
    client: Any | None = None,
    *,
    session_id: str | None = None,
) -> dict[str, Any]:
    opencode_client = client or create_opencode_go_client(
        _opencode_api_key_from_environment()
    )

    response = opencode_client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract questions, answers, and question types from a French radio show "
                    "transcription of Le Jeu des 1000 euros. Read the entire transcription "
                    "through to the end before returning the result.\n\n"
                    "Apply the rules of the game when identifying stages:\n"
                    "- The main round normally contains six distinct questions: three Bleu, "
                    "two Blanche, and one Rouge.\n"
                    "- After those six have first been asked, the host may ask again any main-"
                    "round question that the candidates did not answer correctly. This is a "
                    "second attempt at the same question, not a new question and never a "
                    "Repêchage. Merge all readings and attempts into one item, keep its original "
                    "Bleu, Blanche, or Rouge type, and retain only the answer ultimately confirmed "
                    "as correct by the host. Discard rejected candidate guesses.\n"
                    "- A Repêchage is a new, separate question that can occur only after the main "
                    "round and its second attempts, when the candidates have answered exactly "
                    "five of the six main-round questions correctly. It is commonly explicitly "
                    "introduced as the question de repêchage and often offers three choices or "
                    "uses an audio excerpt. There can be at most one Repêchage in an episode. "
                    "Do not infer Repêchage merely because a question is repeated, reformulated, "
                    "or answered more than once. If the stage is not unambiguous from the "
                    "transcription, preserve the question's main-round type instead.\n"
                    "- The show may then continue with Banco and Super Banco. Include every "
                    "distinct question that was actually asked, but do not invent a stage that "
                    "did not occur.\n\n"
                    "Before returning, verify that no question appears more than once and that "
                    "there is no more than one Repêchage. Do not answer the questions yourself "
                    "or challenge the answer confirmed by the host. Correct obvious "
                    "transcription, grammar, and syntax issues. Return only structured JSON."
                ),
            },
            {
                "role": "user",
                "content": f"Transcription:\n{transcription}",
            },
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "questions_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "questions": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "question": {"type": "string"},
                                    "type": {"type": "string", "enum": question_types},
                                    "answer": {"type": "string"},
                                },
                                "required": ["question", "type", "answer"],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["questions"],
                    "additionalProperties": False,
                },
            },
        },
        extra_headers={
            SESSION_HEADER: session_id or generate_session_id(),
        },
    )

    message = response.choices[0].message if response.choices else None
    raw_content = message.content if message else None

    if not raw_content or not raw_content.strip():
        raise ValueError("OpenCode Go returned an empty extraction response.")

    extracted_data = _parse_extraction_response(raw_content, question_types)
    logging.info("Questions extracted successfully.")

    return extracted_data


def _parse_extraction_response(
    raw_content: str,
    question_types: list[str],
) -> dict[str, Any]:
    content = raw_content.strip()
    fenced_match = _JSON_CODE_FENCE_RE.match(content)

    if fenced_match:
        content = fenced_match.group(1).strip()

    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"OpenCode Go returned invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("OpenCode Go extraction response must be a JSON object.")

    raw_questions = data.get("questions")
    if not isinstance(raw_questions, list):
        raise ValueError(
            "OpenCode Go extraction response must contain a 'questions' list."
        )

    allowed_types = set(question_types)
    questions: list[dict[str, str]] = []

    for index, raw_question in enumerate(raw_questions):
        if not isinstance(raw_question, dict):
            raise ValueError(
                f"Extracted question at index {index} must be a JSON object."
            )

        question = raw_question.get("question")
        answer = raw_question.get("answer")
        question_type = raw_question.get("type")

        if not all(
            isinstance(value, str) and value.strip()
            for value in (question, answer, question_type)
        ):
            raise ValueError(
                f"Extracted question at index {index} must contain non-empty "
                "'question', 'answer', and 'type' strings."
            )

        if question_type not in allowed_types:
            allowed = ", ".join(question_types)
            raise ValueError(
                f"Extracted question at index {index} has an unsupported type: "
                f"{question_type!r}. Allowed types: {allowed}."
            )

        questions.append(
            {
                "question": question.strip(),
                "answer": answer.strip(),
                "type": question_type,
            }
        )

    return {"questions": questions}


def _opencode_api_key_from_environment() -> str:
    api_key = os.environ.get("OPENCODE_API_KEY", "").strip()

    if not api_key:
        raise ValueError("Missing required environment variable: OPENCODE_API_KEY")

    return api_key
