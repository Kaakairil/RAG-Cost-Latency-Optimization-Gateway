# Local Models

The gateway is built to run on free local models. Nothing about cost or latency
optimization requires a paid API, and the design keeps every model call on the
same machine.

## The models

Two generation models are used, both served by Ollama. The small model,
qwen3 with 4 billion parameters, handles simple questions quickly and is the
cheapest tier. The large model, qwen3 with 8 billion parameters, handles complex
questions and retrieval-heavy answers. Embeddings come from the all-minilm
model. All three run locally.

## Why local

Local models have zero per token cost, no rate limits, and no data leaving the
deployment. The tradeoff is raw capability: a local eight billion parameter
model is less powerful than the largest hosted models. The gateway's whole
design, the semantic cache and the complexity router, exists to get good answers
from these modest models by spending them only where needed.

## Ollama integration

The gateway talks to Ollama over its local HTTP API. The embedder calls the
embedding endpoint and the generation code calls the chat endpoint. Both are
plain JSON HTTP calls, so the gateway depends only on Ollama being reachable at
its configured base URL.

## Free tier as the rule

Model selection in this project follows a simple rule: always the best free
option. Hosted models exist and are easy to plug in behind the same interface,
but the default stack, the one that is measured in the golden evaluation, is
the free local one.
