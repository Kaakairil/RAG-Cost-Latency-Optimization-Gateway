"""Fallback confidence gate (PRD §13.7 verbatim).

After the small model answers, decide whether the answer is trustworthy
enough to skip re-running on the large model. PRD §13.7 formula:
empty/<20-char answer -> 0.2; "I don't know"/"not sure"/"cannot find"
phrasing -> 0.3; else min(1.0, 0.5 + 0.5 * top_score).
"""

from __future__ import annotations

import re

# PRD §13.7: answers that usually mean the model did not have the grounding
# it needed. Substrings matched case-insensitively as whole words.
_WEAK_ANSWER_RE = re.compile(
    r"\b(i don'?t know|not sure|cannot find)\b",
    re.IGNORECASE,
)


def confidence(answer: str, retrieval_top_score: float) -> float:
    """Return 0..1 confidence in the small-model answer per PRD §13.7."""
    if not answer or len(answer.strip()) < 20:
        return 0.2
    if _WEAK_ANSWER_RE.search(answer):
        return 0.3
    return min(1.0, 0.5 + 0.5 * retrieval_top_score)


def should_fallback(conf: float, threshold: float) -> bool:
    """True when the small-model confidence is below the threshold."""
    return conf < threshold
