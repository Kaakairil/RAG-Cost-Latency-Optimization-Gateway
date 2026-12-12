"""Heuristic router (PRD §13.6): pick small (cheap) vs large (accurate) model.

Decision order:
1. Complex-hint match in query   -> large (needs reasoning)
2. Confident corpus hit          -> small (retrieval answered it)
3. Query within token budget     -> small (tiny query, cheap risk)
4. Otherwise                     -> large (default to accuracy)
"""

from __future__ import annotations

import re

# PRD §13.6: phrasing that implies multi-step reasoning / synthesis.
# Substrings (case-insensitive), checked against the raw query.
COMPLEX_HINTS = (
    "summarize",
    "compare",
    "contrast",
    "list all",
    "explain",
    "how to",
    "why is",
    "why does",
    "in detail",
    "step by step",
    "differences between",
    "relationship between",
    "pros and cons",
)

# Simple join for a single regex pass (avoids per-hint looping).
_COMPLEX_RE = re.compile(
    r"(?:{})".format("|".join(re.escape(h) for h in COMPLEX_HINTS)),
    re.IGNORECASE,
)


def is_complex(query: str) -> bool:
    """True when query contains any complex-reasoning phrasing."""
    return bool(_COMPLEX_RE.search(query))


def decide(
    query: str,
    top_score: float,
    token_estimate: int,
    *,
    min_retrieval_score: float = 0.75,
    max_tokens_small: int = 40,
) -> str:
    """Route to 'large' when the query is complex or retrieval is weak.

    ``top_score`` is cosine similarity (0..1); 0.0 signals empty retrieval.
    ``token_estimate`` is the raw query token count (word count proxy).
    """
    if is_complex(query):
        return "large"
    if top_score >= min_retrieval_score:
        return "small"
    if token_estimate <= max_tokens_small:
        return "small"
    return "large"
