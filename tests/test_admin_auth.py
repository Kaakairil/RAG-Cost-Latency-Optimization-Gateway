"""Task 9: fix 2.7 — /admin/cache/invalidate requires ADMIN_TOKEN.

Unit tests that run with no live services: the route's DB dependency is
overridden with a stub, and Ollama is not touched. Auth failure (missing or
mismatched token) must be rejected before any DB work, so a 401 here never
reaches the database.

ADMIN_TOKEN is assigned on the `settings` singleton directly, not through the
env, because `settings` is read once at import time by whatever test module
imports `gateway` first — env-based fixture ordering would be fragile.
"""

import pytest
from fastapi.testclient import TestClient

from gateway.config import settings
from gateway.db.session import get_db

AUTH_TOKEN = "test-admin-secret"


class _StubSession:
    """Minimal stand-in for the route's DB dependency — the route commits to
    a namespace that does not exist, so no rows are touched."""

    @staticmethod
    def execute(*_a, **_k):
        return _StubResult()

    def commit(self):
        pass

    def close(self):
        pass


class _StubResult:
    rowcount = 0


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "admin_token", AUTH_TOKEN)
    from gateway.main import app

    app.dependency_overrides[get_db] = lambda: _StubSession()
    try:
        with TestClient(app) as c:
            yield c
    finally:
        app.dependency_overrides.clear()


def test_invalidate_without_token_rejected(client):
    resp = client.post("/admin/cache/invalidate", json={"namespace": "unit-ns"})
    assert resp.status_code == 401


def test_invalidate_with_wrong_token_rejected(client):
    resp = client.post(
        "/admin/cache/invalidate",
        json={"namespace": "unit-ns"},
        headers={"X-Admin-Token": "wrong-secret"},
    )
    assert resp.status_code == 401


def test_invalidate_with_token_accepted(client):
    resp = client.post(
        "/admin/cache/invalidate",
        json={"namespace": "unit-ns"},
        headers={"X-Admin-Token": AUTH_TOKEN},
    )
    assert resp.status_code == 204
