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
    )

    message = response.choices[0].message if response.choices else None
    raw_content = message.content if message else None

    if not raw_content:
        raise ValueError("OpenAI returned an empty extraction response.")

    extracted_data = json.loads(raw_content)
    logging.info("Questions extracted successfully.")

    return extracted_data
