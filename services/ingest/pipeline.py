"""
Ingest pipeline CLI for Pythia.

Orchestrates: load documents → chunk → embed → upload to Pinecone.

Usage:
    python -m services.ingest.pipeline --source-dir ./docs --namespace docs
    python -m services.ingest.pipeline --source-dir ./docs --namespace docs --index-name pythia-docs
    python -m services.ingest.pipeline --help
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from .chunker import Chunk, chunk_documents, chunk_file
from .embedder import embed_batch
from .uploader import ensure_index_exists, upsert_batch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".rst", ".html", ".json"}
DEFAULT_INDEX_NAME = "pythia-docs"
DEFAULT_NAMESPACE = "docs"
DEFAULT_BATCH_SIZE = 100


def _load_documents_from_dir(source_dir: Path) -> list[dict[str, Any]]:
    """
    Recursively load all supported text files from a directory.

    Returns list of document dicts with 'text', 'source', 'heading' keys.
    """
    documents: list[dict[str, Any]] = []

    for ext in SUPPORTED_EXTENSIONS:
        for file_path in source_dir.rglob(f"*{ext}"):
            try:
                if ext == ".json":
                    # Expect JSON as a list of document dicts or a single doc
                    raw = json.loads(file_path.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(raw, list):
                        documents.extend(raw)
                    elif isinstance(raw, dict):
                        documents.append(raw)
                else:
                    text = file_path.read_text(encoding="utf-8", errors="replace")
                    documents.append(
                        {
                            "text": text,
                            "source": str(file_path.resolve()),
                            "heading": file_path.stem,
                        }
                    )
            except Exception as exc:
                logger.warning("Could not load file %s: %s", file_path, exc)

    logger.info("Loaded %d documents from %s", len(documents), source_dir)
    return documents


async def run_pipeline(
    source_dir: str | Path,
    index_name: str = DEFAULT_INDEX_NAME,
    namespace: str = DEFAULT_NAMESPACE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    skip_existing: bool = True,
    pinecone_api_key: str | None = None,
    openai_api_key: str | None = None,
    max_concurrent_embed_batches: int = 5,
) -> dict[str, Any]:
    """
    Run the full ingest pipeline: load → chunk → embed → upload.

    Args:
        source_dir: Directory containing source documents.
        index_name: Pinecone index name.
        namespace: Pinecone namespace.
        batch_size: Embedding and upsert batch size.
        skip_existing: Skip vectors already in Pinecone.
        pinecone_api_key: Optional Pinecone API key.
        openai_api_key: Optional OpenAI API key.
        max_concurrent_embed_batches: Max concurrent embedding API calls.

    Returns:
        Summary dict with counts and elapsed time.
    """
    start_time = time.monotonic()
    source_dir = Path(source_dir)

    if not source_dir.exists():
        raise ValueError(f"Source directory does not exist: {source_dir}")

    # Step 1: Load documents
    logger.info("=== Step 1: Loading documents from %s ===", source_dir)
    documents = _load_documents_from_dir(source_dir)

    if not documents:
        logger.warning("No documents found in %s. Exiting.", source_dir)
        return {"documents": 0, "chunks": 0, "vectors": 0, "upserted": 0, "elapsed_s": 0}

    # Step 2: Chunk documents
    logger.info("=== Step 2: Chunking %d documents ===", len(documents))
    chunks: list[Chunk] = chunk_documents(documents)
    logger.info("Created %d chunks from %d documents.", len(chunks), len(documents))

    if not chunks:
        logger.warning("No chunks produced. Exiting.")
        return {
            "documents": len(documents),
            "chunks": 0,
            "vectors": 0,
            "upserted": 0,
            "elapsed_s": time.monotonic() - start_time,
        }

    # Step 3: Embed chunks in parallel batches
    logger.info("=== Step 3: Embedding %d chunks ===", len(chunks))
    vectors = await embed_batch(
        chunks=chunks,
        batch_size=batch_size,
        max_concurrent_batches=max_concurrent_embed_batches,
        api_key=openai_api_key,
    )
    logger.info("Produced %d vectors.", len(vectors))

    # Step 4: Ensure index exists and upsert
    logger.info("=== Step 4: Uploading to Pinecone index '%s' / namespace '%s' ===", index_name, namespace)
    ensure_index_exists(index_name=index_name, api_key=pinecone_api_key)

    result = upsert_batch(
        vectors=vectors,
        index_name=index_name,
        namespace=namespace,
        batch_size=batch_size,
        skip_existing=skip_existing,
        api_key=pinecone_api_key,
    )

    elapsed = time.monotonic() - start_time

    summary = {
        "documents": len(documents),
        "chunks": len(chunks),
        "vectors": len(vectors),
        "upserted": result["upserted"],
        "skipped": result["skipped"],
        "elapsed_s": round(elapsed, 2),
    }

    logger.info(
        "=== Pipeline complete in %.2fs: %d docs → %d chunks → %d vectors (%d upserted, %d skipped) ===",
        elapsed,
        summary["documents"],
        summary["chunks"],
        summary["vectors"],
        summary["upserted"],
        summary["skipped"],
    )

    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pythia ingest pipeline: load → chunk → embed → upload to Pinecone",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        required=True,
        help="Directory containing source documents (.txt, .md, .rst, .html, .json)",
    )
    parser.add_argument(
        "--index-name",
        type=str,
        default=DEFAULT_INDEX_NAME,
        help="Pinecone index name",
    )
    parser.add_argument(
        "--namespace",
        type=str,
        default=DEFAULT_NAMESPACE,
        help="Pinecone namespace",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Batch size for embedding and upsert",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        default=False,
        help="Re-upsert vectors even if they already exist in Pinecone",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=5,
        help="Max concurrent embedding API batches",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    summary = asyncio.run(
        run_pipeline(
            source_dir=args.source_dir,
            index_name=args.index_name,
            namespace=args.namespace,
            batch_size=args.batch_size,
            skip_existing=not args.no_skip_existing,
            max_concurrent_embed_batches=args.max_concurrent,
        )
    )

    print("\n=== Ingest Summary ===")
    for key, value in summary.items():
        print(f"  {key}: {value}")
