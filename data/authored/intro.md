# Introduction to the RAG Gateway

The RAG Cost & Latency Optimization Gateway is a small API service that sits in
front of a retrieval-augmented generation pipeline. Its job is to make every
request cheaper and faster without making answers worse. It does this with three
levers: a semantic cache, a cost-aware router, and a confidence floor with
fallback.

## What the gateway does

Instead of sending every question to a large language model, the gateway first
asks whether a very similar question has already been answered. If it has, the
stored answer is returned immediately. This is the semantic cache. When the
question is new, the router decides which model should answer it. Simple
questions go to a small local model. Complex questions go to a larger local
model. Both run on the same machine through Ollama, so nothing is ever sent to a
paid API.

## Why cost and latency matter

Token costs grow with every query. Returning a cached answer costs nothing new
and takes a few milliseconds. Choosing a small model for easy questions spends
fewer tokens and answers faster. The gateway exists to push every request down
the cheapest path that still produces a good answer, and to measure, on every
request, which path was taken and how long it took.

## What this help center covers

The other pages in this directory explain each piece of the gateway in turn:
how the semantic cache stores and retrieves answers, how embeddings measure
similarity, how the router and confidence floor decide the path, how observability
records every request, how admin invalidation works, and how to deploy the whole
thing. Read them in any order.
