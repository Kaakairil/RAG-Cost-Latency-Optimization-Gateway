"""Network-free deterministic LLM client for tests and offline runs."""

from gateway.llm.base import LLMOutput


class MockClient:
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
        return LLMOutput(
            text=f"[mock:{model}] {prompt}",
            input_tokens=10,
            output_tokens=20,
        )
