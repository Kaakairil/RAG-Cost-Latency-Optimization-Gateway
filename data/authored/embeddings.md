# Embeddings and Similarity

Both the cache and the corpus depend on embeddings. An embedding is a list of
numbers, a vector, that captures the meaning of a piece of text. Texts with
similar meanings get nearby vectors.

## Choosing the model

The gateway uses the all-minilm-l6-v2 model through Ollama for embeddings. It
produces a 384 dimensional vector for any input text, runs locally, and is free.
Local embedding also keeps all text inside the deployment, which matters when the
corpus is private.

## Normalization

Before a vector is stored, it is L2 normalized: divided by its own length so its
magnitude becomes one. Normalized vectors make cosine similarity equal to the
dot product, which the pgvector index computes efficiently.

## Cosine distance in the database

The cache store queries the vectors table with the pgvector cosine distance
operator. A distance of zero means identical direction, a distance of one means
completely unrelated. The similarity threshold that gates cache hits is simply a
maximum allowed cosine distance.

## Why size matters

A 384 dimensional vector is small enough to store tens of thousands of entries
in one Postgres table and still answer every search in milliseconds. Larger
embedding models give more nuance but cost more memory and time per request, so
the small model is the right default for this gateway.
