"""Router package: heuristic model selection + fallback confidence gating."""

from gateway.router.fallback import confidence, should_fallback
from gateway.router.heuristic import COMPLEX_HINTS, decide, is_complex

__all__ = [
    "COMPLEX_HINTS",
    "confidence",
    "decide",
    "is_complex",
    "should_fallback",
]
