"""Semantic-cache decision policy: kind discriminators, threshold, TTL.

`CachePolicy` centralizes the constants and threshold logic shared by the
cache store and lookups. Kind values match the R1 ruling: a single
`vectors` table where `kind` is either 'corpus' or 'cache'.
"""

from dataclasses import dataclass

from gateway.config import settings


@dataclass(frozen=True)
class CachePolicy:
    """Constants and predicates for semantic-cache decisions."""

    CACHE_KIND = "cache"
    CORPUS_KIND = "corpus"

    sim_threshold: float = settings.cache_sim_threshold
    ttl_seconds: int = settings.cache_ttl_seconds

    def accepts(self, score: float, threshold: float | None = None) -> bool:
        """Return True when a similarity score is a cache hit.

        Hit means `score >= threshold` (defaulting to this policy's
        `sim_threshold`). Threshold is parameterized so callers can
        tighten it per-request without rebuilding the policy.
        """
        return score >= (self.sim_threshold if threshold is None else threshold)


if __name__ == "__main__":
    policy = CachePolicy()
    assert CachePolicy.CACHE_KIND == "cache"
    assert CachePolicy.CORPUS_KIND == "corpus"
    assert policy.sim_threshold == 0.92
    assert policy.ttl_seconds == 86400
    assert policy.accepts(0.92) is True  # boundary: hit at exactly threshold
    assert policy.accepts(0.9199) is False
    assert policy.accepts(0.5, threshold=0.4) is True  # per-call override
    print("policy self-check OK")
