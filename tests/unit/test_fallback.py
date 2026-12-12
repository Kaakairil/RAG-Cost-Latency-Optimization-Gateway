"""Unit tests for gateway.router fallback confidence gating (PRD §13.7).

Pure functions, no DB, no Ollama. Pins the confidence surface: retrieval
below fallback_threshold always yields zero confidence; weak-answer and
terse-answer phrasing discounts push confidence under the trigger.
"""

import pytest


@pytest.mark.parametrize(
    ("answer", "top_score", "expected"),
    [
        # Strong retrieval, substantive answer -> confident, no fallback.
        ("The CLI installs via a one-line curl script.", 0.82, 1.0),
        # Weak retrieval -> zero confidence regardless of answer.
        ("The CLI installs via a one-line curl script.", 0.4, 0.0),
        # Below threshold by a hair also gates to zero.
        ("Pricing is per token.", 0.59, 0.0),
    ],
)
def test_confidence_baseline(answer, top_score, expected):
    from gateway.router import confidence

    assert confidence(answer, top_score) == pytest.approx(expected)


def test_confidence_discounts_terse_answer():
    from gateway.router import confidence

    # Only 3 words, strong retrieval: -0.4.
    assert confidence("Yes. It does. Good.", 0.9) == pytest.approx(0.6)


def test_confidence_discounts_weak_phrasing():
    from gateway.router import confidence

    assert confidence("I cannot provide that information.", 0.8) == pytest.approx(0.5)


def test_confidence_weak_phrasing_also_counts_words():
    from gateway.router import confidence

    # 'cannot' matches weak phrasing (-0.5) but is still terse (<5 words, -0.4)
    assert confidence("I cannot answer that.", 0.95) == pytest.approx(0.1)
    assert confidence("I cannot answer that.", 0.7) == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("answer", "top_score", "expected"),
    [
        ("Detailed answer with enough context.", 0.85, False),
        ("I cannot answer this question.", 0.85, True),
        # Terse (1 word): 1.0 - 0.4 = 0.6, not below 0.6 -> no fallback.
        ("Short.", 0.9, False),
        # Weak retrieval gates confidence to zero -> fallback.
        ("Confident wording.", 0.5, True),
    ],
)
def test_should_fallback(answer, top_score, expected):
    from gateway.router import should_fallback

    assert should_fallback(answer, top_score) is expected


def test_should_fallback_respects_custom_thresholds():
    from gateway.router import should_fallback

    # Only one word: 1.0 - 0.4 = 0.6, exactly at threshold -> no fallback.
    assert should_fallback("Sure", 0.9, confidence_threshold=0.6) is False
    # Raise the bar: same answer now falls back.
    assert should_fallback("Sure", 0.9, confidence_threshold=0.7) is True
