from __future__ import annotations

import json
import logging
import os
import re
import unicodedata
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
_RAW_RESPONSE_LOG_LIMIT = 2000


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
    effective_session_id = session_id or generate_session_id()
    messages = [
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
                "second attempt at the same question, not a new question. Merge all "
                "readings and attempts into one item, keep its original Bleu, Blanche, or "
                "Rouge type, and retain only the answer ultimately confirmed as correct by "
                "the host. Discard rejected candidate guesses.\n"
                "- A Repêchage is a separate question that can occur only after the main "
                "round and its second attempts, when the candidates have answered exactly "
                "five of the six main-round questions correctly. It is commonly explicitly "
                "introduced as the question de repêchage and often offers three choices or "
                "uses an audio excerpt. Ignore every Repêchage question completely: never "
                "include it in the output, and never relabel it as Bleu, Blanche, or Rouge. "
                "Do not mistake a repeated, reformulated, or re-asked main-round question "
                "for a Repêchage; merge those attempts into the original question as "
                "described above.\n"
                "- The show may then continue with Banco and Super Banco. Include every "
                "distinct question that was actually asked, but do not invent a stage that "
                "did not occur.\n\n"
                "Before returning, verify that no question appears more than once and that "
                "no Repêchage question is included. Verify that every question has a "
                "non-empty 'question', 'answer', and 'type' string; never emit empty strings "
                "or blank placeholder entries. Do not answer the questions yourself or "
                "challenge the answer confirmed by the host. Correct obvious transcription, "
                "grammar, and syntax issues. Return only structured JSON."
            ),
        },
        {
            "role": "user",
            "content": f"Transcription:\n{transcription}",
        },
    ]
    response_format = {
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
                                "question": {"type": "string", "minLength": 1},
                                "type": {"type": "string", "enum": question_types},
                                "answer": {"type": "string", "minLength": 1},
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
    }

    raw_content = _request_extraction(
        opencode_client,
        model=model,
        messages=messages,
        response_format=response_format,
        session_id=effective_session_id,
    )

    try:
        extracted_data = _parse_extraction_response(raw_content, question_types)
    except ValueError as exc:
        logging.warning(
            "Extraction response failed validation (%s). Retrying once with "
            "corrective feedback in a fresh session. Raw response: %s",
            exc,
            _truncate_raw_response(raw_content),
        )
        repair_messages = [
            *messages,
            {"role": "user", "content": _build_repair_prompt(str(exc))},
        ]

        repaired_content: str | None = None
        try:
            repaired_content = _request_extraction(
                opencode_client,
                model=model,
                messages=repair_messages,
                response_format=response_format,
                session_id=generate_session_id(),
            )
            extracted_data = _parse_extraction_response(repaired_content, question_types)
        except ValueError as retry_exc:
            logging.error(
                "Extraction repair retry failed (%s). Raw response: %s",
                retry_exc,
                _truncate_raw_response(repaired_content)
                if repaired_content is not None
                else "<empty>",
            )
            raise ValueError(
                f"Extraction failed after repair retry: {retry_exc} "
                f"(initial error: {exc})"
            ) from retry_exc

    logging.info("Questions extracted successfully.")

    return extracted_data


def _request_extraction(
    client: Any,
    *,
    model: str,
    messages: list[dict[str, str]],
    response_format: dict[str, Any],
    session_id: str,
) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format=response_format,
        extra_headers={
            SESSION_HEADER: session_id,
        },
    )

    message = response.choices[0].message if response.choices else None
    raw_content = message.content if message else None

    if not raw_content or not raw_content.strip():
        raise ValueError("OpenCode Go returned an empty extraction response.")

    return raw_content


def _build_repair_prompt(error: str) -> str:
    return (
        f"Your previous response was invalid: {error}\n"
        "Regenerate the complete JSON object from the transcription above, "
        "following the schema exactly. Every question must include non-empty "
        "'question', 'answer', and 'type' strings. Do not include blank "
        "placeholder entries."
    )


def _truncate_raw_response(raw_content: str) -> str:
    content = raw_content.strip()

    if len(content) <= _RAW_RESPONSE_LOG_LIMIT:
        return content

    return f"{content[:_RAW_RESPONSE_LOG_LIMIT]}... [truncated]"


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

        field_values = {
            "question": question,
            "answer": answer,
            "type": question_type,
        }
        invalid_fields = [
            name
            for name, value in field_values.items()
            if not (isinstance(value, str) and value.strip())
        ]

        if invalid_fields:
            details = ", ".join(
                f"{name}={field_values[name]!r}" for name in invalid_fields
            )
            raise ValueError(
                f"Extracted question at index {index} must contain non-empty "
                f"'question', 'answer', and 'type' strings. "
                f"Invalid field(s): {details}"
            )

        if _is_repechage_type(question_type):
            continue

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


def _is_repechage_type(question_type: str) -> bool:
    decomposed = unicodedata.normalize("NFKD", question_type.casefold())
    normalized = "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )
    return normalized.strip() == "repechage"


def _opencode_api_key_from_environment() -> str:
    api_key = os.environ.get("OPENCODE_API_KEY", "").strip()

    if not api_key:
        raise ValueError("Missing required environment variable: OPENCODE_API_KEY")

    return api_key
