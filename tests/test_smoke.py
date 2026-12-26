"""Smoke tests pinning the fixed behaviors end-to-end through the assembled app.

Runs with no live services: `get_db` is overridden with a stub session and
every network seam is monkeypatched, so no Supabase or Ollama is touched.
One assertion per Task 0/3/9 fix (Task 10, fix 3.1-3.4):

- Task 0 (fix 0.1): embed failure -> POST /ask returns 503, not 500.
- Task 3 (fix 2.3): complex-hint regex matches whole words only, so "whyso"
  is not "why" ("but why is the sky blue" still routes to large).
- Task 9 (fix 2.7): /admin/cache/invalidate rejects a missing token with 401.
"""

import pytest
from fastapi.testclient import TestClient


class _StubSession:
    @staticmethod
    def execute(*_a, **_k):
        return _StubResult()

    def add(self, *_a, **_k):
        pass

    def commit(self):
        pass

    def close(self):
        pass


class _StubResult:
    rowcount = 0


@pytest.fixture
def client():
    from gateway.db.session import get_db
    from gateway.main import app

    app.dependency_overrides[get_db] = lambda: _StubSession()
    try:
        with TestClient(app) as c:
            yield c
    finally:
        app.dependency_overrides.clear()


def test_ask_returns_503_when_embedder_fails(client, monkeypatch):
    """Task 0 fix 0.1: an embed failure raises out of `ask` and main.py's
    handler returns 503, so the client never sees the old 500."""
    from gateway.api import routes_ask
    from gateway.cache.embedder import EmbedError

    def _boom(text_input):
        raise EmbedError("ollama /api/embed request failed")

    monkeypatch.setattr(routes_ask, "embed", _boom)

    resp = client.post("/ask", json={"query": "trigger the 503 path"})
    assert resp.status_code == 503
    assert resp.json()["detail"] == "ollama /api/embed request failed"


def test_complex_hint_matches_whole_words_only():
    """Task 3 fix 2.3: the complex-hint alternation is word-boundary-sealed.
    "whyso" is not "why", so a short confident query with no hint stays small.
    """
    from gateway.router.heuristic import decide

    # top_score 0.8 >= 0.75, 5 tokens <= 40, and "but why is the sky blue"
    # contains the standalone hint "why" -> large.
    assert decide("but why is the sky blue", 0.8, 5) == "large"
    # Same length/score but no standalone hint -> small.
    assert decide("sky blue heights", 0.8, 3) == "small"
    # The boundary: "whyso" must not fire the hint.
    assert decide("whyso heights", 0.8, 2) == "small"


def test_admin_invalidate_requires_token(client):
    """Task 9 fix 2.7: cache invalidation without X-Admin-Token is 401."""
    from gateway.config import settings

    settings.admin_token = "smoke-secret"
    try:
        resp = client.post("/admin/cache/invalidate", json={"namespace": "smoke-ns"})
        assert resp.status_code == 401
    finally:
        settings.admin_token = ""
