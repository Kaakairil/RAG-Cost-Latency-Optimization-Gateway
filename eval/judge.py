"""Quality judge for eval runs.

Scores a generated answer against a golden reference on a 0..5 scale.
Judge runs through Ollama (``eval_judge_model``, temp 0) and is excluded
from latency percentiles — it is a measurement instrument, not the product.
"""

from __future__ import annotations

import re

from gateway.config import settings

_SCORE_RE = re.compile(r"(\d(?:\.\d+)?)")

_FAILURES_SENTINEL = "__JUDGE_FAILURE__"


def parse_score(raw: str) -> float | None:
    """Extract the first standalone number from judge output, clipped to 0..5.

    Returns None when no number parses (judge failed / refused to score).
    """
    match = _SCORE_RE.search(raw or "")
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    return max(0.0, min(5.0, value))


_PROMPT = """You are a strict answer-quality judge.

Reference answer to the user's question:
{reference}

Generated answer to be scored:
{generated}

Score the generated answer 0 to 5 on correctness and completeness against the
reference: 0 = unrelated or wrong, 3 = partially correct, 5 = fully correct
and complete. Reply with only a single number, nothing else."""


def judge_answer(
    query: str, reference: str, generated: str, llm, *, model: str | None = None
) -> tuple[float | None, str]:
    """Score ``generated`` against ``reference``. Returns (score, raw_judge_text).

    A judge failure (LLM error or unparseable reply) yields (None, raw) — the
    caller records it, and the row still counts toward latency/cost.
    """
    model = model or settings.eval_judge_model
    prompt = _PROMPT.format(reference=reference, generated=generated or "<no answer>")
    try:
        out = llm.generate(prompt, "", model, temperature=0.0)
        text = getattr(out, "text", str(out))
    except Exception:
        return None, _FAILURES_SENTINEL
    return parse_score(text), text
