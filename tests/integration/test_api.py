"""Integration tests for Task 11 HTTP routes against real Supabase.

Exercises the assembled FastAPI `app`: GET /health, GET /metrics, and
POST /admin/cache/invalidate (via TestClient — httpx, no live server).
Gated like other integration tests: marked `integration` (deselected by
default addopts) and skipped unless SUPABASE_DB_URL points at a real
database.
"""

import os

import pytest
from fastapi.testclient import TestClient

SENTINEL_URL = "postgresql://nouser@localhost:5432/nodb"


@pytest.fixture(autouse=True)
def _real_db_env(monkeypatch):
    """Point SUPABASE_DB_URL at the real URL, or skip before any gateway import."""
    url = os.environ.get("SUPABASE_DB_URL")
    if not url:
        monkeypatch.setenv("SUPABASE_DB_URL", SENTINEL_URL)
        pytest.skip("SUPABASE_DB_URL not set")
    monkeypatch.setenv("SUPABASE_DB_URL", url)


@pytest.fixture
def client():
    """TestClient over the assembled app (import inside so env is patched first)."""
    from gateway.main import app

    with TestClient(app) as c:
        yield c


@pytest.mark.integration
def test_health_reports_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {"status", "db", "vector"}
    assert body["status"] == "ok"
    assert body["db"] == "ok"


@pytest.mark.integration
def test_metrics_returns_prd_shape(client):
    resp = client.get("/metrics?window=1h")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {
        "requests",
        "cache_hit_rate",
        "cost_usd",
        "p50_latency_ms",
        "p95_latency_ms",
        "model_distribution",
    }


@pytest.mark.integration
def test_admin_cache_invalidate_returns_204(client):
    resp = client.post("/admin/cache/invalidate", json={"namespace": "integration-metrics"})
    assert resp.status_code == 204


@pytest.mark.integration
def test_admin_cache_invalidate_rejects_missing_namespace(client):
    resp = client.post("/admin/cache/invalidate", json={})
    assert resp.status_code == 422
