"""Render the PRD §16 evaluation table from two eval result JSONs.

Consumes ``eval_results/{baseline,optimized}.json`` and emits
``eval_results/report.md`` with a comparison table and per-query judge snapshot.
"""

from __future__ import annotations

from pathlib import Path

_KEYS = ("cost", "p50", "p95", "mean_quality", "cache_hit_rate")

_ROW_LABELS = {
    "cost": "Total cost (golden set, USD)",
    "p50": "p50 latency (ms)",
    "p95": "p95 latency (ms)",
    "mean_quality": "Mean quality (0-5)",
    "cache_hit_rate": "Cache hit rate",
}

# PRD §16 rows: lower-is-better vs higher-is-better, for the annotations column.
_DIRECTION = {
    "cost": "lower is better",
    "p50": "lower is better",
    "p95": "lower is better",
    "mean_quality": "higher is better",
    "cache_hit_rate": "higher is better",
}


def _fmt(value: float, key: str) -> str:
    if key == "cost":
        return f"{value:.4f}"
    if key in ("p50", "p95"):
        return f"{value:.1f}"
    return f"{value:.3f}"


def _delta_pct(base: float, opt: float) -> str:
    """Optimized vs baseline as a signed % of baseline: (opt/base - 1)."""
    if not base:
        return "n/a"
    return f"{(opt / base - 1.0) * 100.0:+.1f}%"


def render_report(base: dict, opt: dict, out_path: str | Path) -> str:
    """Write the PRD §16 markdown table to ``out_path``; returns the text."""
    lines = [
        "# RAG Gateway eval report",
        "",
        "| Metric | Baseline | Optimized | Delta |",
        "|---|---|---|---|",
    ]
    for key in _KEYS:
        lines.append(
            f"| {_ROW_LABELS[key]} | {_fmt(base[key], key)} | {_fmt(opt[key], key)} "
            f"| {_delta_pct(base[key], opt[key])} ({_DIRECTION[key]}) |"
        )
    lines += [
        "",
        "Judge snapshot: per-query scores and failures recorded in the result "
        "JSONs; judge calls excluded from p50/p95.",
    ]
    text = "\n".join(lines) + "\n"
    Path(out_path).write_text(text, encoding="utf-8")
    return text
