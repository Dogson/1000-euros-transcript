from __future__ import annotations

import json
import logging
from typing import Any

from openai import OpenAI


def extract_questions_and_answers(
    transcription: str,
    model: str,
    question_types: list[str],
    client: Any | None = None,
) -> dict[str, Any]:
    openai_client = client or OpenAI()

    response = openai_client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract questions, answers, and question types from a French radio show "
                    "transcription. Read the entire transcription through to the end before "
                    "returning the result. The show may continue after the blue, white, and red "
                    "questions with Repêchage, Banco, and Super Banco questions; include every "
                    "question that was actually asked in all those stages. Do not invent a stage "
                    "that did not occur. Do not answer the questions yourself. Do not challenge "
                    "the answers given in the show. Correct obvious transcription, grammar, and "
                    "syntax issues. If an answer is repeated, keep it only once. Return only "
                    "structured JSON."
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
    )

    message = response.choices[0].message if response.choices else None
    raw_content = message.content if message else None

    if not raw_content:
        raise ValueError("OpenAI returned an empty extraction response.")

    extracted_data = json.loads(raw_content)
    logging.info("Questions extracted successfully.")

    return extracted_data
