from __future__ import annotations

from mille_euros_transcript.transcript_quality import (
    ISSUE_ENGLISH_DRIFT,
    ISSUE_TOO_SHORT,
    find_transcript_issues,
)

FRENCH_TRANSCRIPT = (
    "Mon petit France Inter présente les Odyssées de Laure Grand-Besançon en langue "
    "des signes française, accessibles aux sourds et malentendants. Spartacus, Frida "
    "Kahlo, Pelé, Gustave Eiffel : nous allons vous raconter leur histoire. Le jeu "
    "des mille euros est enregistré aujourd'hui à Cagny, dans le Calvados. "
    "Monsieur le maire est dans le public, et les candidats sont prêts à répondre."
)

ENGLISH_TRANSCRIPT = (
    "Welcome to the show. Today we are going to talk about the history of the game "
    "and you will hear what the candidates have to say. It is a very good question, "
    "and they know the answer. This is the story that everyone wants to hear."
)

MIXED_TRANSCRIPT = (
    FRENCH_TRANSCRIPT
    + " The host then reads a question about the history of the region. "
    + "The candidate does not know the answer and the public is very surprised. "
)


def test_french_transcript_has_no_issues():
    assert find_transcript_issues(FRENCH_TRANSCRIPT) == ()


def test_english_transcript_is_flagged_as_drift():
    assert ISSUE_ENGLISH_DRIFT in find_transcript_issues(ENGLISH_TRANSCRIPT)


def test_short_french_transcript_is_flagged_as_too_short():
    assert find_transcript_issues("Bonjour à tous.") == (ISSUE_TOO_SHORT,)


def test_empty_transcript_is_too_short():
    assert find_transcript_issues("   ") == (ISSUE_TOO_SHORT,)


def test_min_words_threshold_is_configurable():
    text = "Bonjour à tous les auditeurs de France Inter."

    assert find_transcript_issues(text) == (ISSUE_TOO_SHORT,)
    assert find_transcript_issues(text, min_words=5) == ()


def test_mixed_transcript_with_multiple_english_sentences_is_flagged():
    issues = find_transcript_issues(MIXED_TRANSCRIPT, min_words=10)

    assert issues == (ISSUE_ENGLISH_DRIFT,)


def test_single_english_sentence_in_french_transcript_is_not_flagged():
    text = (
        FRENCH_TRANSCRIPT
        + " Le générique dit Welcome to the show and now let us play."
    )

    assert find_transcript_issues(text) == ()
