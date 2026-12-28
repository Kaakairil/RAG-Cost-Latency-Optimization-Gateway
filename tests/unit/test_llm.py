"""Unit tests for the LLM client abstraction (network mocked; no I/O)."""

import pytest


@pytest.fixture(autouse=True)
def _cfg_env(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "x")


class FakeResp:
    def __init__(self, status_code=200, json=None):
        self.status_code = status_code
        self._json = json
        self.text = "fake body"

    def json(self):
        return self._json


GOOD_JSON = {
    "message": {"content": "answer"},
    "prompt_eval_count": 12,
    "eval_count": 3,
}


def test_mock_client_returns_expected():
    from gateway.llm import MockClient

    c = MockClient()
    out = c.generate("q", "ctx", "qwen3:4b")
    assert out.text.startswith("[mock:qwen3:4b]")
    assert out.input_tokens == 10 and out.output_tokens == 20


def test_mock_client_deterministic():
    from gateway.llm import MockClient

    a = MockClient().generate("q", "ctx", "qwen3:4b")
    b = MockClient().generate("q", "ctx", "qwen3:4b")
    assert a == b


def test_ollama_client_payload(monkeypatch):
    import gateway.llm.ollama_client as oc
    from gateway.llm import OllamaClient

    captured = {}

    def fake_post(self, *args, **kw):
        captured.update(kw)
        return FakeResp(json=GOOD_JSON)

    monkeypatch.setattr(oc.httpx.Client, "post", fake_post)
    out = OllamaClient().generate("q", "ctx", "qwen3:8b")

    body = captured["json"]
    assert body["model"] == "qwen3:8b"
    assert body["stream"] is False
    assert body["think"] is False
    assert body["options"]["temperature"] == 0.0 and body["options"]["seed"] == 42
    assert body["options"]["top_p"] == 0.9 and body["options"]["top_k"] == 40
    assert out.text == "answer" and out.input_tokens == 12 and out.output_tokens == 3


def test_ollama_client_message_roles(monkeypatch):
    import gateway.llm.ollama_client as oc
    from gateway.llm import OllamaClient

    captured = {}

    def fake_post(self, *args, **kw):
        captured.update(kw)
        return FakeResp(json=GOOD_JSON)

    monkeypatch.setattr(oc.httpx.Client, "post", fake_post)
    OllamaClient().generate("the prompt", "the context", "qwen3:8b")

    messages = captured["json"]["messages"]
    assert messages[0] == {"role": "system", "content": "the context"}
    assert messages[1] == {"role": "user", "content": "the prompt"}


def test_ollama_client_uses_configured_url(monkeypatch):
    import gateway.llm.ollama_client as oc
    from gateway.config import settings
    from gateway.llm import OllamaClient

    urls = []

    def fake_post(self, url, **kw):
        urls.append(url)
        return FakeResp(json=GOOD_JSON)

    monkeypatch.setattr(oc.httpx.Client, "post", fake_post)
    OllamaClient().generate("q", "ctx", "qwen3:8b")
    assert urls == [f"{settings.ollama_url}/api/chat"]


def test_ollama_client_non_200_raises(monkeypatch):
    import gateway.llm.ollama_client as oc
    from gateway.llm import LLMError, OllamaClient

    monkeypatch.setattr(
        oc.httpx.Client, "post", lambda self, *a, **kw: FakeResp(status_code=500)
    )
    with pytest.raises(LLMError, match="500"):
        OllamaClient().generate("q", "ctx", "qwen3:8b")


def test_ollama_client_bad_shape_raises(monkeypatch):
    import gateway.llm.ollama_client as oc
    from gateway.llm import LLMError, OllamaClient

    monkeypatch.setattr(
        oc.httpx.Client,
        "post",
        lambda self, *a, **kw: FakeResp(json={"unexpected": True}),
    )
    with pytest.raises(LLMError):
        OllamaClient().generate("q", "ctx", "qwen3:8b")


def test_ollama_client_timeout_comes_from_settings():
    """Generation timeout is configurable (LLM_TIMEOUT_S), not a hardcoded 60 s."""
    from gateway.config import settings
    from gateway.llm import ollama_client

    assert ollama_client._client.timeout.read == settings.llm_timeout_s
