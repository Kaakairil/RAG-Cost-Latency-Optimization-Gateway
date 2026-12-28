"""run_eval completion rule: failed rows must not block finalizing a run."""

from eval.run_eval import _is_complete


def _row(failed=False, score=None):
    return {"failed": failed, "score": score}


def test_complete_when_every_row_judged():
    assert _is_complete(["a", "b"], {"a": _row(score=4.0), "b": _row(score=0.0)})


def test_deterministic_failure_does_not_block():
    """A row that failed (e.g. LLM timeout) counts as final, not pending."""
    assert _is_complete(["a", "b"], {"a": _row(score=5.0), "b": _row(failed=True)})


def test_unjudged_answer_is_incomplete():
    assert not _is_complete(["a"], {"a": _row(score=None)})


def test_missing_row_is_incomplete():
    assert not _is_complete(["a", "b"], {"a": _row(score=3.0)})
