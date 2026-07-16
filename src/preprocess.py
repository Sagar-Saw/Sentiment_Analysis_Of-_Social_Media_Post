# src/preprocess.py
"""
Text normalization for the Sentix sentiment pipeline.

The same clean_text() function is used at training, evaluation, and
inference time — if you change the defaults here, re-run train.py so the
vectorizer/model are refit on the new representation.

Deliberately dependency-free (no NLTK download step): the stopword list
and contraction map below are small, hardcoded, and good enough for
short social-media text.
"""

import re
from typing import FrozenSet

# Negation words are excluded on purpose — "not", "no", "never" etc. carry
# real sentiment signal and should survive stopword removal.
STOPWORDS: FrozenSet[str] = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "of", "at", "by", "for",
    "with", "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then", "once",
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "having", "do", "does", "did", "doing", "this", "that", "these",
    "those", "i", "you", "he", "she", "it", "we", "they", "them", "his",
    "her", "its", "our", "their", "my", "your", "me", "him", "us",
})

# Expand contractions before punctuation is stripped, so "won't" doesn't
# collapse into "wont" and lose its negation.
_CONTRACTIONS = {
    "won't": "will not",
    "can't": "cannot",
    "n't": " not",
    "'re": " are",
    "'s": " is",
    "'d": " would",
    "'ll": " will",
    "'ve": " have",
    "'m": " am",
}

_URL_RE = re.compile(r"http\S+|www\S+|https\S+", re.MULTILINE)
_MENTION_RE = re.compile(r"@\w+")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")  # "sooooo" -> "soo"
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def _expand_contractions(text: str) -> str:
    for pattern, replacement in _CONTRACTIONS.items():
        text = text.replace(pattern, replacement)
    return text


def clean_text(
    text,
    remove_stopwords: bool = True,
    collapse_repeats: bool = True,
) -> str:
    """
    Normalize one piece of raw text for TF-IDF vectorization.

    Pipeline: lowercase -> expand contractions -> strip URLs/@mentions ->
    collapse repeated characters -> drop non-letters -> remove stopwords ->
    collapse whitespace.

    Args:
        text: Raw input (any type; coerced to str).
        remove_stopwords: Drop common function words (negations kept).
        collapse_repeats: Normalize elongated words like "sooooo good".

    Returns:
        Cleaned, lowercase, whitespace-normalized text.
    """
    text = str(text).lower()
    text = _expand_contractions(text)
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)

    if collapse_repeats:
        text = _REPEAT_CHAR_RE.sub(r"\1\1", text)

    text = _NON_ALPHA_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()

    if remove_stopwords:
        text = " ".join(w for w in text.split() if w not in STOPWORDS)

    return text