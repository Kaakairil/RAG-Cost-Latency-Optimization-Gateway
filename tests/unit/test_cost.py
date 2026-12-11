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
