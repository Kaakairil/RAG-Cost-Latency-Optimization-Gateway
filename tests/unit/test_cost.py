"""Unit tests for the token cost model (pure functions; no I/O)."""

import pytest


def test_compute_cost_gpt4o_mini():
    from gateway.observability import compute_cost

    assert compute_cost("gpt-4o-mini", 1000, 0) == pytest.approx(0.00015, rel=1e-3)


def test_unknown_model_zero():
    from gateway.observability import compute_cost

    assert compute_cost("nope", 5, 5) == 0.0


def test_larger_qwen_costs_more():
    """Guards the vendor price direction: 8B must not undercut 4B."""
    from gateway.observability import compute_cost

    assert compute_cost("qwen3:8b", 1000, 1000) > compute_cost("qwen3:4b", 1000, 1000)


def test_compute_cost_normalizes_tool_suffix():
    """Local Ollama model aliases in .env carry -gpu/-cpu suffixes; the PRICE
    table is keyed on the bare model name. Suffix must not zero out cost."""
    from gateway.observability import compute_cost

    assert compute_cost("qwen3:4b-gpu", 1000, 1000) == pytest.approx(
        compute_cost("qwen3:4b", 1000, 1000)
    )
    assert compute_cost("qwen3:8b-cpu", 1000, 1000) == pytest.approx(
        compute_cost("qwen3:8b", 1000, 1000)
    )


def test_compute_cost_zero_unknown_suffix_model_still_zero():
    """Normalization only maps known base names; unknown stays 0."""
    from gateway.observability import compute_cost

    assert compute_cost("nope-gpu", 5, 5) == 0.0


def test_instruct_small_model_is_priced_like_4b():
    """The default small model (non-thinking `qwen3:4b-instruct`) must carry the
    4B list price, not fall through to 0.0 and inflate routing savings."""
    from gateway.observability import compute_cost

    assert compute_cost("qwen3:4b-instruct", 1000, 1000) > 0.0
    assert compute_cost("qwen3:4b-instruct", 1000, 1000) == pytest.approx(
        compute_cost("qwen3:4b", 1000, 1000)
    )
