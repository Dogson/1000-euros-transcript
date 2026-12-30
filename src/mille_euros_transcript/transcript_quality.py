from __future__ import annotations

import re

ISSUE_TOO_SHORT = "too_short"
ISSUE_ENGLISH_DRIFT = "english_drift"
DEFAULT_MIN_WORDS = 20

_WORD_RE = re.compile(r"[a-zà-öø-ÿ]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# Function words that are frequent in French but rare in English, and vice versa.
# Ambiguous words shared by both languages ("on", "a", "or", "son") are excluded.
_FRENCH_STOPWORDS = frozenset(
    {
        "le", "la", "les", "de", "des", "du", "et", "est", "que", "qui", "qu",
        "dans", "un", "une", "pour", "pas", "sur", "avec", "ce", "cette", "ces",
        "il", "elle", "ils", "elles", "nous", "vous", "je", "tu", "au", "aux",
        "en", "se", "ne", "plus", "mais", "ou", "où", "sa", "ses", "leur",
        "leurs", "sont", "être", "avoir", "fait", "comme", "bien", "tout",
        "tous", "toute", "toutes", "aussi", "donc", "alors", "oui", "non",
        "monsieur", "madame",
    }
)

_ENGLISH_STOPWORDS = frozenset(
    {
        "the", "and", "you", "is", "are", "was", "were", "of", "to", "in",
        "that", "it", "for", "with", "this", "have", "has", "had", "not", "but",
        "they", "we", "he", "she", "what", "who", "how", "from", "at", "be",
        "as", "by", "i", "me", "my", "your", "our", "his", "her", "them",
        "there", "here", "do", "does", "did", "can", "will", "would", "could",
        "should", "just", "so", "if", "an", "these", "those", "about", "into",
        "out", "up", "down", "all", "no", "yes", "one", "two", "three", "very",
        "well", "know", "think", "going", "get", "got", "want", "like", "hello",
        "welcome", "thank", "thanks", "good", "morning", "today",
    }
)


def find_transcript_issues(
    text: str,
    *,
    min_words: int = DEFAULT_MIN_WORDS,
) -> tuple[str, ...]:
    """Return quality issue codes detected in a transcript."""

    stripped = text.strip()
    tokens = _WORD_RE.findall(stripped.lower())

    issues: list[str] = []

    if len(tokens) < min_words:
        issues.append(ISSUE_TOO_SHORT)

    if _has_english_drift(stripped, tokens):
        issues.append(ISSUE_ENGLISH_DRIFT)

    return tuple(issues)


def _has_english_drift(text: str, tokens: list[str]) -> bool:
    french_hits = sum(1 for token in tokens if token in _FRENCH_STOPWORDS)
    english_hits = sum(1 for token in tokens if token in _ENGLISH_STOPWORDS)

    if english_hits >= 8 and english_hits >= 2 * max(french_hits, 1):
        return True

    eligible_sentences = 0
    english_sentences = 0

    for sentence in _SENTENCE_SPLIT_RE.split(text):
        sentence_tokens = _WORD_RE.findall(sentence.lower())

        if len(sentence_tokens) < 5:
            continue

        eligible_sentences += 1

        if _is_english_sentence(sentence_tokens):
            english_sentences += 1

    if english_sentences < 2:
        return False

    return english_sentences >= 3 or english_sentences / eligible_sentences >= 0.1


def _is_english_sentence(tokens: list[str]) -> bool:
    french_hits = sum(1 for token in tokens if token in _FRENCH_STOPWORDS)
    english_hits = sum(1 for token in tokens if token in _ENGLISH_STOPWORDS)

    return english_hits >= 2 and english_hits >= 3 * max(french_hits, 1)
