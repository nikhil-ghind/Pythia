"""
Pinecone uploader for Pythia ingest pipeline.

Upserts vectors in batches of 100, idempotent (skips existing IDs),
with a tqdm progress bar.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm

from .embedder import Vector

logger = logging.getLogger(__name__)

UPSERT_BATCH_SIZE = 100
DEFAULT_NAMESPACE = "docs"
INDEX_DIMENSION = 1536
INDEX_METRIC = "cosine"


def _get_pinecone_client(api_key: str | None = None) -> Pinecone:
    """Create and return a Pinecone client instance."""
    key = api_key or os.environ.get("PINECONE_API_KEY")
    if not key:
        raise ValueError("PINECONE_API_KEY not set in environment or provided as argument")
    return Pinecone(api_key=key)


def ensure_index_exists(
    index_name: str,
    dimension: int = INDEX_DIMENSION,
    metric: str = INDEX_METRIC,
    cloud: str = "aws",
    region: str = "us-east-1",
    api_key: str | None = None,
) -> None:
    """
    Create a Pinecone serverless index if it does not already exist.

    Args:
        index_name: Name of the Pinecone index.
        dimension: Vector dimension (1536 for text-embedding-3-small).
        metric: Distance metric (cosine, euclidean, dotproduct).
        cloud: Cloud provider for serverless (aws, gcp, azure).
        region: Cloud region.
        api_key: Optional Pinecone API key.
    """
    pc = _get_pinecone_client(api_key)

    existing = {idx.name for idx in pc.list_indexes()}
    if index_name in existing:
        logger.info("Index '%s' already exists, skipping creation.", index_name)
        return

    logger.info("Creating index '%s' (dimension=%d, metric=%s)...", index_name, dimension, metric)
    pc.create_index(
        name=index_name,
        dimension=dimension,
        metric=metric,
        spec=ServerlessSpec(cloud=cloud, region=region),
    )
    logger.info("Index '%s' created successfully.", index_name)


def _fetch_existing_ids(
    index,
    ids: list[str],
    namespace: str,
) -> set[str]:
    """
    Query Pinecone to find which IDs already exist in the namespace.

    Uses fetch() to check batches. Returns the set of IDs that exist.
    """
    existing: set[str] = set()
    # Pinecone fetch accepts up to 1000 IDs at once
    fetch_batch_size = 1000

    for i in range(0, len(ids), fetch_batch_size):
        batch_ids = ids[i : i + fetch_batch_size]
        try:
            result = index.fetch(ids=batch_ids, namespace=namespace)
            # result.vectors is a dict {id: vector_object}
            existing.update(result.vectors.keys())
        except Exception as exc:
            logger.warning("Error fetching existing IDs batch: %s", exc)
            # Continue without skipping — prefer upserting over failing

    return existing


def upsert_batch(
    vectors: list[Vector],
    index_name: str,
    namespace: str = DEFAULT_NAMESPACE,
    batch_size: int = UPSERT_BATCH_SIZE,
    skip_existing: bool = True,
    api_key: str | None = None,
) -> dict[str, int]:
    """
    Upsert vectors into Pinecone in batches with progress bar.

    Args:
        vectors: List of Vector objects to upsert.
        index_name: Pinecone index name.
        namespace: Namespace within the index.
        batch_size: Vectors per upsert call.
        skip_existing: If True, fetch existing IDs and skip them.
        api_key: Optional Pinecone API key.

    Returns:
        Dict with counts: {"total": N, "upserted": M, "skipped": K}
    """
    if not vectors:
        logger.info("No vectors to upsert.")
        return {"total": 0, "upserted": 0, "skipped": 0}

    pc = _get_pinecone_client(api_key)
    index = pc.Index(index_name)

    total = len(vectors)
    skipped = 0
    upserted_count = 0

    # Determine which IDs to skip
    skip_ids: set[str] = set()
    if skip_existing:
        all_ids = [v.id for v in vectors]
        logger.info("Checking %d IDs for existing vectors in namespace '%s'...", len(all_ids), namespace)
        skip_ids = _fetch_existing_ids(index, all_ids, namespace)
        if skip_ids:
            logger.info("Found %d existing vectors to skip.", len(skip_ids))

    # Filter vectors to upsert
    vectors_to_upsert = [v for v in vectors if v.id not in skip_ids]
    skipped = total - len(vectors_to_upsert)

    if not vectors_to_upsert:
        logger.info("All %d vectors already exist. Nothing to upsert.", total)
        return {"total": total, "upserted": 0, "skipped": skipped}

    logger.info(
        "Upserting %d vectors (skipping %d existing) into '%s/%s'...",
        len(vectors_to_upsert),
        skipped,
        index_name,
        namespace,
    )

    # Upsert in batches with progress bar
    batches = [
        vectors_to_upsert[i : i + batch_size]
        for i in range(0, len(vectors_to_upsert), batch_size)
    ]

    with tqdm(total=len(vectors_to_upsert), desc="Upserting vectors", unit="vec") as pbar:
        for batch in batches:
            pinecone_records = [
                {
                    "id": v.id,
                    "values": v.values,
                    "metadata": _sanitize_metadata(v.metadata),
                }
                for v in batch
            ]

            try:
                index.upsert(vectors=pinecone_records, namespace=namespace)
                upserted_count += len(batch)
                pbar.update(len(batch))
            except Exception as exc:
                logger.error("Failed to upsert batch of %d vectors: %s", len(batch), exc)
                raise

    logger.info(
        "Upsert complete: %d upserted, %d skipped, %d total.",
        upserted_count,
        skipped,
        total,
    )

    return {"total": total, "upserted": upserted_count, "skipped": skipped}


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """
    Sanitize metadata for Pinecone: only strings, numbers, and booleans are allowed.
    Lists of strings are also allowed.
    """
    sanitized: dict[str, Any] = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)):
            sanitized[key] = value
        elif isinstance(value, list) and all(isinstance(v, str) for v in value):
            sanitized[key] = value
        elif value is None:
            sanitized[key] = ""
        else:
            sanitized[key] = str(value)
    return sanitized
