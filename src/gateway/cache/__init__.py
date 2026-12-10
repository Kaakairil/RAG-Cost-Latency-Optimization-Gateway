"""Semantic cache package: policy, embedder, pgvector-backed store."""

from gateway.cache.embedder import embed
from gateway.cache.policy import CachePolicy
from gateway.cache.store_pgvector import CacheStore

__all__ = ["CachePolicy", "CacheStore", "embed"]
