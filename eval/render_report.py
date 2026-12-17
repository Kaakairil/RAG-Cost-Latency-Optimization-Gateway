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


def _excluded(base: dict, opt: dict) -> set[str]:
    """Ids that failed in EITHER arm — must drop from both sides to compare
    apples-to-apples. Rows absent from a side's per-row data are kept (old
    results from before `rows` was recorded)."""
    b = {i for i, r in base.get("rows", {}).items() if r.get("failed")}
    o = {i for i, r in opt.get("rows", {}).items() if r.get("failed")}
    return b | o


def _narrow(result: dict, drop: set[str]) -> dict:
    """Recompute result aggregate over rows NOT in `drop`."""
    rows = [r for i, r in result.get("rows", {}).items() if i not in drop]
    if not rows:
        return dict(result, n=0)
    lat = [r["latency_ms"] for r in rows]
    scores = [r["score"] for r in rows if r.get("score") is not None]
    n = len(rows)
    route_counts: dict[str, int] = {}
    for r in rows:
        route_counts[r["route"]] = route_counts.get(r["route"], 0) + 1
    return {
        **result,
        "n": n,
        "cost": sum(r["cost_usd"] for r in rows),
        "p50": _percentile(lat, 0.50),
        "p95": _percentile(lat, 0.95),
        "mean_quality": (sum(scores) / len(scores)) if scores else 0.0,
        "cache_hit_rate": route_counts.get("cache", 0) / n if n else 0.0,
        "failures": sum(1 for r in rows if r["failed"]),
        "route_counts": route_counts,
    }


def _percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile; 0.0 for an empty sample."""
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def render_report(
    base: dict,
    opt: dict,
    out_path: str | Path,
    *,
    exclude_failed: bool = False,
) -> str:
    """Write the PRD §16 markdown table to ``out_path``; returns the text.

    With ``exclude_failed``, ids that failed in either arm are dropped from
    both arms' aggregates so transient DB/network failures do not inflate
    latency percentiles. Only works when both results carry per-row ``rows``.
    """
    if exclude_failed:
        drop = _excluded(base, opt)
        if drop:
            base = _narrow(base, drop)
            opt = _narrow(opt, drop)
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
    if exclude_failed and drop:
        lines += [
            "",
            f"Failed rows ({len(drop):d}, excluded from both arms): "
            + ", ".join(sorted(drop))
            + ".",
        ]
    text = "\n".join(lines) + "\n"
    Path(out_path).write_text(text, encoding="utf-8")
    return text
