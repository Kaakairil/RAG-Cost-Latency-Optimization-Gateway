"""Metrics aggregation over the `requests` log table (Task 11).

`window_metrics` runs the PRD §13.14 aggregate query for the current time
window and returns the §10 metric keys. The SQL lives in a module constant so
unit tests can assert on the statement without a database; the window size is
a bound parameter (`:m`) so it can never be interpolated into the query.
"""

from sqlalchemy import text

WINDOW_SQL = text(
    """
    with w as (
      select * from public.requests
      where created_at >= now() - (:m || ' minutes')::interval
    )
    select
      count(*)                                    as requests,
      avg(case when cache_hit then 1 else 0 end)  as cache_hit_rate,
      sum(cost_usd)                               as cost_usd,
      percentile_cont(0.5) within group (order by latency_ms)  as p50,
      percentile_cont(0.95) within group (order by latency_ms) as p95
    from w
    """
)


def window_metrics(db, minutes: int = 60) -> dict:
    """Return the §10 metric dict for the trailing `minutes` window."""
    row = db.execute(WINDOW_SQL, {"m": minutes}).mappings().one()
    return dict(row)
