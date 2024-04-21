"""
Redis semantic cache for Pythia.

Caches search responses keyed by query embedding similarity.
A query is a cache hit if its embedding has cosine similarity >= 0.97
with any cached query embedding. TTL defaults to 300 seconds.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from typing import Any

import redis.asyncio as aioredis

logger = logging.getLogger(__name__)

DEFAULT_TTL = 300  # seconds
SIMILARITY_THRESHOLD = 0.97
EMBEDDING_DIM = 1536

# Redis key prefixes
CACHE_EMBEDDING_PREFIX = "pythia:cache:emb:"
CACHE_RESPONSE_PREFIX = "pythia:cache:resp:"
CACHE_INDEX_KEY = "pythia:cache:index"  # Sorted set of cache keys by timestamp


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")

    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


class SemanticCache:
    """
    Redis-backed semantic cache for search responses.

    Stores query embeddings and associated SearchResponse objects.
    On lookup, embeds the query and scans cached embeddings for cosine
    similarity >= SIMILARITY_THRESHOLD (0.97). On hit, returns the cached
    response without running the full agent pipeline.

    Note: For production at high scale, consider using Faiss or a dedicated
    approximate nearest-neighbor index to replace the linear scan.
    """

    def __init__(
        self,
        redis_url: str | None = None,
        ttl: int = DEFAULT_TTL,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        max_cache_size: int = 10_000,
    ) -> None:
        self.ttl = ttl
        self.similarity_threshold = similarity_threshold
        self.max_cache_size = max_cache_size

        url = redis_url or os.environ.get("REDIS_URL", "redis://localhost:6379")
        self._redis = aioredis.from_url(url, encoding="utf-8", decode_responses=True)

        logger.info(
            "SemanticCache initialized: ttl=%ds, threshold=%.2f, redis=%s",
            ttl,
            similarity_threshold,
            url,
        )

    async def get(
        self,
        query_embedding: list[float],
    ) -> dict[str, Any] | None:
        """
        Look up a cached response by query embedding similarity.

        Scans all cached embeddings for cosine similarity >= threshold.
        Returns the most similar cached response if found, else None.

        Args:
            query_embedding: The query vector to match against.

        Returns:
            Cached response dict or None if no cache hit.
        """
        try:
            # Get all cached embedding keys
            cached_keys: list[str] = await self._redis.zrange(CACHE_INDEX_KEY, 0, -1)

            if not cached_keys:
                return None

            best_key: str | None = None
            best_similarity = -1.0

            # Scan through cached embeddings for similarity
            for key in cached_keys:
                emb_json = await self._redis.get(f"{CACHE_EMBEDDING_PREFIX}{key}")
                if not emb_json:
                    continue  # Expired entry, skip

                try:
                    cached_emb: list[float] = json.loads(emb_json)
                except (json.JSONDecodeError, ValueError):
                    continue

                similarity = _cosine_similarity(query_embedding, cached_emb)
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_key = key

            if best_key is None or best_similarity < self.similarity_threshold:
                logger.debug(
                    "Cache miss (best similarity: %.4f < %.2f)",
                    best_similarity,
                    self.similarity_threshold,
                )
                return None

            # Fetch the cached response
            response_json = await self._redis.get(f"{CACHE_RESPONSE_PREFIX}{best_key}")
            if not response_json:
                logger.debug("Cache key found but response expired: %s", best_key)
                return None

            logger.debug(
                "Cache hit (similarity: %.4f >= %.2f, key: %s)",
                best_similarity,
                self.similarity_threshold,
                best_key,
            )
            return json.loads(response_json)

        except Exception as exc:
            logger.warning("Cache get error (non-fatal): %s", exc)
            return None

    async def set(
        self,
        query_embedding: list[float],
        response: dict[str, Any],
        ttl: int | None = None,
    ) -> str | None:
        """
        Cache a search response keyed by query embedding.

        Args:
            query_embedding: The query vector used to retrieve the response.
            response: The SearchResponse dict to cache.
            ttl: Override default TTL in seconds.

        Returns:
            Cache key string, or None if caching failed.
        """
        effective_ttl = ttl if ttl is not None else self.ttl

        try:
            # Generate a unique key for this cache entry
            import hashlib
            emb_str = json.dumps(query_embedding[:8])  # Use first 8 dims for key uniqueness
            timestamp = time.time()
            key = hashlib.md5(f"{emb_str}:{timestamp}".encode()).hexdigest()[:16]

            # Store embedding and response with TTL
            pipe = self._redis.pipeline()
            pipe.set(
                f"{CACHE_EMBEDDING_PREFIX}{key}",
                json.dumps(query_embedding),
                ex=effective_ttl,
            )
            pipe.set(
                f"{CACHE_RESPONSE_PREFIX}{key}",
                json.dumps(response),
                ex=effective_ttl,
            )
            pipe.zadd(CACHE_INDEX_KEY, {key: timestamp})

            await pipe.execute()

            # Trim cache index to max_cache_size (remove oldest entries)
            await self._evict_if_needed()

            logger.debug("Cached response with key: %s (ttl=%ds)", key, effective_ttl)
            return key

        except Exception as exc:
            logger.warning("Cache set error (non-fatal): %s", exc)
            return None

    async def _evict_if_needed(self) -> None:
        """Remove oldest entries if cache exceeds max_cache_size."""
        try:
            size = await self._redis.zcard(CACHE_INDEX_KEY)
            if size > self.max_cache_size:
                excess = size - self.max_cache_size
                # Get oldest keys to remove
                old_keys: list[str] = await self._redis.zrange(CACHE_INDEX_KEY, 0, excess - 1)
                if old_keys:
                    pipe = self._redis.pipeline()
                    for k in old_keys:
                        pipe.delete(f"{CACHE_EMBEDDING_PREFIX}{k}")
                        pipe.delete(f"{CACHE_RESPONSE_PREFIX}{k}")
                    pipe.zrem(CACHE_INDEX_KEY, *old_keys)
                    await pipe.execute()
                    logger.debug("Evicted %d old cache entries.", len(old_keys))
        except Exception as exc:
            logger.warning("Cache eviction error (non-fatal): %s", exc)

    async def invalidate(self, key: str) -> None:
        """Manually invalidate a cache entry by key."""
        try:
            await self._redis.delete(
                f"{CACHE_EMBEDDING_PREFIX}{key}",
                f"{CACHE_RESPONSE_PREFIX}{key}",
            )
            await self._redis.zrem(CACHE_INDEX_KEY, key)
            logger.debug("Invalidated cache key: %s", key)
        except Exception as exc:
            logger.warning("Cache invalidation error: %s", exc)

    async def clear(self) -> None:
        """Clear all cache entries."""
        try:
            keys = await self._redis.zrange(CACHE_INDEX_KEY, 0, -1)
            if keys:
                pipe = self._redis.pipeline()
                for k in keys:
                    pipe.delete(f"{CACHE_EMBEDDING_PREFIX}{k}")
                    pipe.delete(f"{CACHE_RESPONSE_PREFIX}{k}")
                pipe.delete(CACHE_INDEX_KEY)
                await pipe.execute()
            logger.info("Cleared %d cache entries.", len(keys))
        except Exception as exc:
            logger.warning("Cache clear error: %s", exc)

    async def stats(self) -> dict[str, Any]:
        """Return cache statistics."""
        try:
            size = await self._redis.zcard(CACHE_INDEX_KEY)
            return {
                "size": size,
                "max_size": self.max_cache_size,
                "ttl": self.ttl,
                "threshold": self.similarity_threshold,
            }
        except Exception as exc:
            logger.warning("Cache stats error: %s", exc)
            return {"error": str(exc)}

    async def close(self) -> None:
        """Close the Redis connection."""
        await self._redis.aclose()
