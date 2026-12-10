"""Grounded generation: compose retrieved chunks into the LLM system context."""

from gateway.llm.base import LLMClient, LLMOutput

INSTRUCTION = "Answer the question using ONLY the context."


def build_context(chunks: list[str]) -> str:
    """Join retrieved chunks under a grounding instruction."""
    return f"{INSTRUCTION}\nContext:\n" + "\n\n".join(chunks)


def generate(
    llm: LLMClient,
    prompt: str,
    context: str,
    model: str,
) -> LLMOutput:
    """Generate an answer from `prompt` grounded in `context`.

    `context` is the already-joined corpus text; it is prefixed with the
    grounding instruction so the model cannot answer from its own knowledge.
    """
    return llm.generate(prompt, f"{INSTRUCTION}\nContext:\n{context}", model)
