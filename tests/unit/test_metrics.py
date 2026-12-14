"""Unit tests for metrics window query (Task 11).

No DB. `window_metrics` builds the PRD §13.14 aggregate SQL and maps the row
back to the §10 metric keys. The test fakes the session: a stub `execute`
returns a mappings-like object, proving the keys survive the `dict(row)`
round-trip and that the window bound-param reaches the statement.
"""


def _import(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql://u:p@h:5432/db")
    from gateway.observability.metrics import WINDOW_SQL, window_metrics

    return WINDOW_SQL, window_metrics


class _Mappings:
    """Pretends to be a CursorResult: `mappings().one()` yields a Mapping."""

    def one(self):
        return {
            "requests": 1284,
            "cache_hit_rate": 0.38,
            "cost_usd": 0.910000,
            "p50": 380,
            "p95": 1420,
        }


class _FakeSession:
    def __init__(self):
        self.stmt = None
        self.params = None

    def execute(self, stmt, params):
        self.stmt = stmt
        self.params = params
        return _Result()


class _Result:
    """Pretends to be a CursorResult: `mappings().one()` yields a Mapping."""

    def mappings(self):
        return _Mappings()


def test_window_metrics_aggregates_expected_keys(monkeypatch):
    WINDOW_SQL, window_metrics = _import(monkeypatch)
    fake = _FakeSession()

    result = window_metrics(fake, minutes=60)

    assert set(result.keys()) == {
        "requests",
        "cache_hit_rate",
        "cost_usd",
        "p50",
        "p95",
    }
    assert result["requests"] == 1284
    assert result["cache_hit_rate"] == 0.38
    assert result["cost_usd"] == 0.91
    assert result["p50"] == 380
    assert result["p95"] == 1420


def test_window_metrics_passes_window_as_bound_param(monkeypatch):
    WINDOW_SQL, window_metrics = _import(monkeypatch)
    fake = _FakeSession()

    window_metrics(fake, minutes=30)

    assert fake.params == {"m": 30}
