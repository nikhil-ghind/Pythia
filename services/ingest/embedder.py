"""
Async batch embedder for Pythia ingest pipeline.

Uses OpenAI text-embedding-3-small with exponential backoff on rate limits.
Produces Vector objects ready for Pinecone upsert.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

import openai
from openai import AsyncOpenAI

from .chunker import Chunk

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536
DEFAULT_BATCH_SIZE = 100
MAX_RETRIES = 5
BASE_BACKOFF = 1.0  # seconds


@dataclass
class Vector:
    """Pinecone-ready vector with ID, values, and metadata."""

    id: str
    values: list[float]
    metadata: dict[str, Any]


async def _embed_single_batch(
    client: AsyncOpenAI,
    texts: list[str],
    batch_index: int,
) -> list[list[float]]:
    """
    Embed a single batch of texts with exponential backoff on rate limits.

    Args:
        client: Async OpenAI client.
        texts: List of text strings to embed.
        batch_index: Batch index for logging.

    Returns:
        List of embedding vectors (list of floats).

    Raises:
        openai.RateLimitError: If max retries exceeded.
        openai.APIError: On non-rate-limit API errors after retries.
    """
    for attempt in range(MAX_RETRIES):
        try:
            response = await client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texts,
                dimensions=EMBEDDING_DIMENSIONS,
            )
            return [item.embedding for item in response.data]

        except openai.RateLimitError as exc:
            wait_time = BASE_BACKOFF * (2**attempt)
            logger.warning(
                "Rate limit hit for batch %d (attempt %d/%d). Retrying in %.1fs. Error: %s",
                batch_index,
                attempt + 1,
                MAX_RETRIES,
                wait_time,
                str(exc),
            )
            if attempt == MAX_RETRIES - 1:
                raise
            await asyncio.sleep(wait_time)

        except openai.APIConnectionError as exc:
            wait_time = BASE_BACKOFF * (2**attempt)
            logger.warning(
                "Connection error for batch %d (attempt %d/%d). Retrying in %.1fs. Error: %s",
                batch_index,
                attempt + 1,
                MAX_RETRIES,
                wait_time,
                str(exc),
            )
            if attempt == MAX_RETRIES - 1:
                raise
            await asyncio.sleep(wait_time)

        except openai.APIStatusError as exc:
            # 5xx errors are retryable; 4xx (except 429) are not
            if exc.status_code >= 500:
                wait_time = BASE_BACKOFF * (2**attempt)
                logger.warning(
                    "Server error %d for batch %d (attempt %d/%d). Retrying in %.1fs.",
                    exc.status_code,
                    batch_index,
                    attempt + 1,
                    MAX_RETRIES,
                    wait_time,
                )
                if attempt == MAX_RETRIES - 1:
                    raise
                await asyncio.sleep(wait_time)
            else:
                raise

    # Should never reach here
    raise RuntimeError(f"Failed to embed batch {batch_index} after {MAX_RETRIES} retries")


async def embed_batch(
    chunks: list[Chunk],
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_concurrent_batches: int = 5,
    api_key: str | None = None,
) -> list[Vector]:
    """
    Embed a list of Chunks in parallel batches.

    Texts are batched into groups of `batch_size`, then up to
    `max_concurrent_batches` are sent concurrently. Each batch
    has exponential backoff on rate limit errors.

    Args:
        chunks: List of Chunk objects to embed.
        batch_size: Number of texts per API call (max 100 for OpenAI).
        max_concurrent_batches: Max concurrent API calls.
        api_key: Optional OpenAI API key (falls back to OPENAI_API_KEY env var).

    Returns:
        List of Vector objects in the same order as input chunks.
    """
    if not chunks:
        return []

    client = AsyncOpenAI(api_key=api_key) if api_key else AsyncOpenAI()

    # Split into batches
    batches: list[list[Chunk]] = []
    for i in range(0, len(chunks), batch_size):
        batches.append(chunks[i : i + batch_size])

    logger.info(
        "Embedding %d chunks in %d batches (batch_size=%d, max_concurrent=%d)",
        len(chunks),
        len(batches),
        batch_size,
        max_concurrent_batches,
    )

    # Semaphore to limit concurrency
    semaphore = asyncio.Semaphore(max_concurrent_batches)

    async def embed_with_semaphore(batch: list[Chunk], idx: int) -> list[list[float]]:
        async with semaphore:
            texts = [c.text for c in batch]
            return await _embed_single_batch(client, texts, idx)

    start_time = time.monotonic()

    # Run all batches concurrently (respecting semaphore limit)
    tasks = [embed_with_semaphore(batch, i) for i, batch in enumerate(batches)]
    batch_results = await asyncio.gather(*tasks)

    elapsed = time.monotonic() - start_time
    logger.info(
        "Embedded %d chunks in %.2fs (%.1f chunks/s)",
        len(chunks),
        elapsed,
        len(chunks) / elapsed if elapsed > 0 else float("inf"),
    )

    # Flatten batch results into Vectors, preserving order
    vectors: list[Vector] = []
    for batch, embeddings in zip(batches, batch_results):
        for chunk, embedding in zip(batch, embeddings):
            vectors.append(
                Vector(
                    id=chunk.id,
                    values=embedding,
                    metadata=chunk.metadata,
                )
            )

    return vectors


async def embed_texts(
    texts: list[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    api_key: str | None = None,
) -> list[list[float]]:
    """
    Embed raw text strings (no Chunk wrapping needed).

    Args:
        texts: List of text strings.
        batch_size: Batch size for API calls.
        api_key: Optional OpenAI API key.

    Returns:
        List of embedding vectors.
    """
    if not texts:
        return []

    client = AsyncOpenAI(api_key=api_key) if api_key else AsyncOpenAI()
    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]

    all_embeddings: list[list[float]] = []
    for idx, batch in enumerate(batches):
        embeddings = await _embed_single_batch(client, batch, idx)
        all_embeddings.extend(embeddings)

    return all_embeddings
