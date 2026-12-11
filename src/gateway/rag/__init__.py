"""Baseline RAG package: retriever, generator, pipeline."""

from gateway.rag.generator import generate
from gateway.rag.pipeline import RagResult, ask
from gateway.rag.retriever import retrieve

__all__ = ["RagResult", "ask", "generate", "retrieve"]
