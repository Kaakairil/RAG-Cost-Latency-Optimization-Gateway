"""Fallback confidence gate (PRD §13.7).

After the small model answers, decide whether the answer is trustworthy
enough to skip re-running on the large model. Low retrieval score or a
weak/hallucinated answer shape means "not confident" -> route to large.
"""

from __future__ import annotations

import re

# Answers that usually mean the model did not have the grounding it needed.
_WEAK_ANSWER_RE = re.compile(
    r"\b(cannot|can't|unable|unknown|unclear|not sure|insufficient|"
    r"does not .*specified|could not find|no information)\b",
    re.IGNORECASE,
)

# Below this many words an answer is too terse to trust.
_MIN_ANSWER_WORDS = 5


def confidence(
    answer: str,
    top_score: float,
    *,
    fallback_threshold: float = 0.6,
    min_answer_words: int = _MIN_ANSWER_WORDS,
) -> float:
    """Return 0..1 confidence in the small-model answer.

    Starts at 1.0 and discounts for: weak retrieval, terse answer,
    and generic-hedge phrasing. ``fallback_threshold`` is the minimum
    retrieval score to trust at all (below it confidence is 0).
    """
    if top_score < fallback_threshold:
        return 0.0

    score = 1.0
    if len(answer.split()) < min_answer_words:
        score -= 0.4
    if _WEAK_ANSWER_RE.search(answer):
        score -= 0.5
    return max(score, 0.0)


def should_fallback(
    answer: str,
    top_score: float,
    *,
    confidence_threshold: float = 0.6,
    fallback_threshold: float = 0.6,
) -> bool:
    """True when the small-model answer is untrustworthy -> run large."""
    return confidence(answer, top_score) < confidence_threshold
