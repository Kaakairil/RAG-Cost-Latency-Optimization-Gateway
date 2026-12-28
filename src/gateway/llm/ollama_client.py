"""Ollama chat client for local `/api/chat` (raw httpx, stream=false)."""

import httpx

from gateway.config import settings
from gateway.llm.base import LLMError, LLMOutput

# One shared connection pool for the gateway's lifetime (fix 2.8); every call
# gets the same configurable timeout (LLM_TIMEOUT_S). httpx.Client is
# thread-safe once created.
_client = httpx.Client(timeout=settings.llm_timeout_s)


def _parse(data: object) -> LLMOutput:
    """Validate an /api/chat response shape and extract text + token counts."""
    if not isinstance(data, dict):
        raise LLMError(f"ollama /api/chat bad response shape: {data!r:.200}")
    message = data.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    prompt_eval_count = data.get("prompt_eval_count")
    eval_count = data.get("eval_count")
    if (
        not isinstance(content, str)
        or not isinstance(prompt_eval_count, int)
        or not isinstance(eval_count, int)
    ):
        raise LLMError(f"ollama /api/chat bad response shape: {data!r:.200}")
    return LLMOutput(
        text=content,
        input_tokens=prompt_eval_count,
        output_tokens=eval_count,
    )


class OllamaClient:
    def generate(
        self,
        prompt: str,
        context: str,
        model: str,
        temperature: float = 0.0,
        seed: int = 42,
        top_p: float = 0.9,
        top_k: int = 40,
    ) -> LLMOutput:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": context},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "think": False,
            "options": {
                "temperature": temperature,
                "seed": seed,
                "top_p": top_p,
                "top_k": top_k,
            },
        }
        try:
            response = _client.post(
                f"{settings.ollama_url}/api/chat",
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise LLMError(f"ollama /api/chat request failed: {exc}") from exc
        if response.status_code != 200:
            raise LLMError(
                f"ollama /api/chat returned {response.status_code}: {response.text[:200]}"
            )
        return _parse(response.json())
