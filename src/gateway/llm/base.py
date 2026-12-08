"""Core LLM types: output dataclass and client protocol."""

from dataclasses import dataclass
from typing import Protocol


class LLMError(Exception):
    """Raised when an LLM backend fails or responds badly."""


@dataclass
class LLMOutput:
    text: str
    input_tokens: int
    output_tokens: int


class LLMClient(Protocol):
    def generate(
        self,
        prompt: str,
        context: str,
        model: str,
        temperature: float = 0.0,
        seed: int = 42,
        top_p: float = 0.9,
        top_k: int = 40,
    ) -> LLMOutput: ...
