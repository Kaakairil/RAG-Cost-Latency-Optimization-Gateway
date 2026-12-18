"""Unit tests for gateway.router fallback confidence gating (PRD §13.7).

Pure functions, no DB, no Ollama. Pins the PRD §13.7 verbatim confidence
formula: empty/short answer (<20 chars) -> 0.2; "I don't know"/"not
sure"/"cannot find" -> 0.3; else min(1.0, 0.5 + 0.5 * top_score); and the
gate `conf < threshold -> fallback`.
"""

import pytest

from gateway.router.fallback import confidence, should_fallback


@pytest.mark.parametrize(
    ("answer", "top_score", "expected"),
    [
        # Empty / too-short answer -> 0.2 (PRD first clause, checked
        # before the weak-phrasing clause).
        ("", 0.9, 0.2),
        ("Sure.", 0.9, 0.2),
        ("I don't know.", 0.9, 0.2),  # 14 chars < 20 -> 0.2, not 0.3
        # Weak-/unknown-answer phrasing, long enough -> 0.3 (second clause).
        ("I am not sure about that.", 0.9, 0.3),
        ("I cannot find that information.", 0.8, 0.3),
        # Substantive answer -> min(1, 0.5 + 0.5*top) (PRD third clause).
        ("A detailed answer that fully addresses the question.", 0.9, 0.95),
        ("A detailed answer that fully addresses the question.", 0.4, 0.7),
        ("A detailed answer that fully addresses the question.", 0.0, 0.5),
    ],
)
def test_confidence(answer, top_score, expected):
    assert confidence(answer, top_score) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("conf", "threshold", "expected"),
    [
        (0.9, 0.6, False),
        (0.2, 0.6, True),
        (0.6, 0.6, False),  # boundary: equal is not below -> no fallback
        (0.5, 0.6, True),
    ],
)
def test_should_fallback(conf, threshold, expected):
    assert should_fallback(conf, threshold) is expected


def test_should_fallback_respects_threshold_argument():
    assert should_fallback(0.7, 0.6) is False
    assert should_fallback(0.7, 0.8) is True
