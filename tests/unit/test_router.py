"""Unit tests for gateway.router heuristic routing (PRD §13.6).

No DB, no Ollama. Pins the decision surface: complex queries always go
large; confident retrieval or tiny queries go small; everything else
defaults to large.
"""

def test_complex_hint_routes_to_large():
    from gateway.router import decide

    assert decide("Summarize the key points of the doc", 0.95, 12) == "large"


def test_compare_hint_routes_to_large_even_when_recall_is_low():
    from gateway.router import decide

    assert decide("compare the two approaches", 0.4, 4) == "large"


def test_complex_hint_is_case_insensitive():
    from gateway.router import decide

    assert decide("PLEASE EXPLAIN how billing works", 0.98, 6) == "large"


def test_confident_retrieval_routes_to_small():
    from gateway.router import decide

    assert decide("install steps", 0.88, 2) == "small"


def test_high_score_wins_over_long_query():
    from gateway.router import decide

    assert decide("how do I set up the api key", 0.9, 60) == "small"


def test_tiny_query_routes_small_even_with_weak_score():
    from gateway.router import decide

    assert decide("pricing", 0.3, 1) == "small"


def test_long_query_with_weak_score_defaults_to_large():
    from gateway.router import decide

    assert (
        decide("what happens when the database connection drops mid request", 0.2, 50)
        == "large"
    )


def test_empty_retrieval_zero_score_never_routes_small_on_length():
    from gateway.router import decide

    assert (
        decide("a moderately long question without retrieval context", 0.0, 50)
        == "large"
    )


def test_decide_thresholds_respect_arguments():
    from gateway.router import decide

    # Custom max_tokens_small: even a 3-token query with weak score goes large.
    assert (
        decide("a b c", 0.3, 3, max_tokens_small=2, min_retrieval_score=0.9) == "large"
    )


def test_is_complex_matches_phrases():
    from gateway.router import is_complex

    assert is_complex("list all the errors")
    assert is_complex("relationship between X and Y")
    assert not is_complex("set the port to 8080")
