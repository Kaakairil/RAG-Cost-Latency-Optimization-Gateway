"""GET /metrics route (Task 11, PRD §10, §13.14).

`window_metrics` returns the aggregate keys p50/p95; the route renames them
to the §10 API names (`p50_latency_ms`, `p95_latency_ms`) and adds the
`model_distribution` of the same window (fraction of requests per model).
The distribution query is a second aggregate over `requests`; tying both to
the same `:m` window so the block is one consistent snapshot.
"""

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from gateway.db.session import get_db
from gateway.observability.metrics import window_metrics

router = APIRouter(prefix="/metrics", tags=["metrics"])

MODEL_DIST_SQL = text(
    """
    select model, count(*) as n
    from public.requests
    where created_at >= now() - (:m || ' minutes')::interval
    group by model
    """
)


def model_distribution(db, minutes: int) -> dict[str, float]:
    """Fraction of requests per model within the window; unknown model -> 0."""
    rows = db.execute(MODEL_DIST_SQL, {"m": minutes}).mappings().all()
    total = sum(row["n"] for row in rows) or 1
    return {row["model"]: round(row["n"] / total, 4) for row in rows}


@router.get("")
def metrics(window: str = "1h", db: Session = Depends(get_db)) -> dict:
    """Return the §10 metric dict for the trailing window (`1h`, `6h`, `24h`)."""
    unit = window[-1]
    if window[:-1].isdigit() and unit in {"m", "h", "d"}:
        minutes = {"m": 1, "h": 60, "d": 1440}[unit] * int(window[:-1])
    else:
        minutes = 60
    base = window_metrics(db, minutes=minutes)
    return {
        "requests": base["requests"],
        "cache_hit_rate": _num(base["cache_hit_rate"]),
        "cost_usd": _num(base["cost_usd"]),
        "p50_latency_ms": _num(base["p50"]),
        "p95_latency_ms": _num(base["p95"]),
        "model_distribution": model_distribution(db, minutes),
    }


def _num(v) -> float:
    """Coerce DB numeric/None to a JSON-safe float."""
    return 0.0 if v is None else float(v)
