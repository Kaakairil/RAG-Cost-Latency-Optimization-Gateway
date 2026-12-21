"""Unit tests for gateway.router heuristic routing (PRD §13.6 verbatim).

No DB, no Ollama. Pins the PRD §13.6 decision order: weak retrieval ->
large; long query -> large; complex hint -> large; else small. Constants
are the PRD's verbatim COMPLEX_HINTS tuple.
"""

from gateway.router.heuristic import COMPLEX_HINTS, decide, is_complex


def test_weak_retrieval_routes_to_large():
    # top_score 0.3 < min_retrieval_score 0.75 -> weak retrieval -> large,
    # even for a tiny query (PRD §13.6 first rule).
    assert decide("pricing", 0.3, 1) == "large"


def test_empty_retrieval_zero_score_routes_to_large():
    assert decide("a moderately long question without context", 0.0, 6) == "large"


def test_long_query_routes_to_large_even_with_high_score():
    # 60 tokens > router_max_tokens_small 40 -> long_query -> large,
    # regardless of retrieval score (PRD §13.6 second rule).
    assert decide("how do I set up the api key", 0.9, 60) == "large"


def test_verbatim_hint_routes_to_large():
    assert decide("compare the two approaches", 0.95, 4) == "large"


def test_difference_hint_routes_to_large():
    assert decide("what is the difference between X and Y", 0.95, 8) == "large"


def test_why_hint_routes_to_large():
    assert decide("why is the api slow", 0.95, 5) == "large"


def test_non_verbatim_phrasing_routes_small_when_confident():
    # "summarize"/"explain" alone are NOT PRD §13.6 hints -> strong
    # retrieval + short -> small.
    assert decide("Summarize the key points", 0.95, 4) == "small"
    assert decide("explain how billing works", 0.98, 4) == "small"


def test_confident_short_simple_query_routes_to_small():
    assert decide("install steps", 0.88, 2) == "small"


def test_decide_thresholds_respect_arguments():
    # Custom max_tokens_small + min_retrieval_score: weak score still large.
    assert (
        decide("a b c", 0.3, 3, max_tokens_small=2, min_retrieval_score=0.9) == "large"
    )
    # Confident + within budget under custom thresholds -> small.
    assert (
        decide("a b c", 0.95, 2, max_tokens_small=3, min_retrieval_score=0.9) == "small"
    )


def test_complex_hints_are_prd_verbatim():
    # PRD §13.6 verbatim tuple; deviations from it are spec drift.
    assert COMPLEX_HINTS == (
        "compare",
        "versus",
        "vs",
        "why",
        "difference",
        "explain step by step",
    )


def test_is_complex_matches_only_verbatim_hints():
    assert is_complex("what is the difference between X and Y")
    assert is_complex("explain step by step how to deploy")
    assert is_complex("compare A versus B")
    assert not is_complex("list all the errors")
    assert not is_complex("relationship between X and Y")
    assert not is_complex("set the port to 8080")


def test_is_complex_requires_word_boundaries():
    """Fix 2.3: hints are whole words, not substrings.

    "whyso" must not match "why", and "divs" must not match "vs".
    """
    assert is_complex("whyso") is False
    assert is_complex("why") is True
    assert is_complex("compare X vs Y") is True
    assert is_complex("the divs are red") is False
    assert is_complex("versus AI") is True
    assert is_complex("the ad isversus the other") is False
