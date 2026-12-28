"""Grounded generation: compose retrieved chunks into the LLM system context."""

from gateway.llm.base import LLMClient, LLMOutput

# "I don't know" is deliberate: the fallback gate (router/fallback.py) scores
# that phrase as a weak answer, so an out-of-context refusal from the small
# model escalates to the large model instead of being served as-is.
INSTRUCTION = (
    "Answer the question using ONLY the context. Answer directly and concisely. "
    "If the context does not contain the answer, reply exactly: I don't know."
)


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
