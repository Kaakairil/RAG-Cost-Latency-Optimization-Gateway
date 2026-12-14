# Architecture

The gateway is a FastAPI application with four main surfaces: the ask endpoint,
the metrics endpoint, the admin endpoint, and a health endpoint. Behind those
surfaces are four cooperating modules: the embedder, the cache store, the router,
and observability.

## Ask pipeline

A request arrives at the ask endpoint. The flow is always the same. First the
question is embedded. Second the cache store runs a similarity search over the
semantic cache. Third the router decides whether the match is strong enough, and
if not, which model should answer. Fourth the question and any retrieved context
are sent to the chosen model. Fifth the answer is written back into the cache and
returned with a small envelope describing which path was taken.

## Cache store

The cache store talks to Postgres with the pgvector extension. Each cached
answer is a row with an embedding, the question text, the answer text, the model
that produced it, and a timestamp. Similarity search is a cosine distance query
over the embedding column.

## Embedder

Every question and every corpus chunk is turned into a 384 dimensional vector by
the embedder, which calls Ollama's embedding endpoint for the all-minilm model.
No vector is ever stored or compared before it is normalized.

## Observability

Each request writes one metrics row: which path was taken, the model, the cost in
tokens, and the latency. The metrics endpoint rolls these up over a moving time
window into percentiles and rates.
