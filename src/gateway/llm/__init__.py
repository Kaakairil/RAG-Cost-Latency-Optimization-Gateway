"""LLM client abstraction (Task 5)."""

from gateway.llm.base import LLMClient, LLMError, LLMOutput
from gateway.llm.mock_client import MockClient
from gateway.llm.ollama_client import OllamaClient

__all__ = ["LLMClient", "LLMError", "LLMOutput", "MockClient", "OllamaClient"]
