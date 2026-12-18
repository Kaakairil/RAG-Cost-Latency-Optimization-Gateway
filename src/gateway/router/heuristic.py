"""Heuristic router (PRD §13.6): pick small (cheap) vs large (accurate) model.

PRD §13.6 decision order:
1. Weak retrieval (`top_score < min_retrieval_score`) -> large
2. Long query (`token_estimate > max_tokens_small`)   -> large
3. Complex-hint match in query                         -> large
4. Otherwise                                           -> small
"""

from __future__ import annotations

import re

# PRD §13.6 verbatim: phrasing that implies multi-step reasoning / synthesis.
# Substrings (case-insensitive), checked against the raw query.
COMPLEX_HINTS = (
    "compare",
    "versus",
    "vs",
    "why",
    "difference",
    "explain step by step",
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
    """Route to 'large' per PRD §13.6 order (weak first, then long, then
    complex); 'small' only when none of the strong signals fire.

    ``top_score`` is cosine similarity (0..1); 0.0 signals empty retrieval.
    ``token_estimate`` is the raw query token count (word count proxy).
    """
    if top_score < min_retrieval_score:
        return "large"
    if token_estimate > max_tokens_small:
        return "large"
    if is_complex(query):
        return "large"
    return "small"
