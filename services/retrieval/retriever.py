"""
Pinecone retriever for Pythia.

Dense vector search with top_k=20 and optional metadata filtering.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

from pinecone import Pinecone

from services.ingest.embedder import embed_texts

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 20
DEFAULT_NAMESPACE = "docs"
DEFAULT_INDEX_NAME = "pythia-docs"


@dataclass
class RetrievedChunk:
    """A chunk returned from vector search with its relevance score."""

    id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        return self.metadata.get("source", "")

    @property
    def heading(self) -> str:
        return self.metadata.get("heading", "")


class PineconeRetriever:
    """
    Dense vector retriever backed by Pinecone.

    Embeds the query using OpenAI text-embedding-3-small, then queries
    Pinecone for the top_k most similar vectors. Supports metadata filtering.
    """

    def __init__(
        self,
        index_name: str = DEFAULT_INDEX_NAME,
        namespace: str = DEFAULT_NAMESPACE,
        top_k: int = DEFAULT_TOP_K,
        pinecone_api_key: str | None = None,
        openai_api_key: str | None = None,
    ) -> None:
        self.index_name = index_name
        self.namespace = namespace
        self.top_k = top_k
        self._openai_api_key = openai_api_key

        api_key = pinecone_api_key or os.environ.get("PINECONE_API_KEY")
        if not api_key:
            raise ValueError("PINECONE_API_KEY not set in environment or provided as argument")

        self._pc = Pinecone(api_key=api_key)
        self._index = self._pc.Index(index_name)

        logger.info(
            "PineconeRetriever initialized: index=%s, namespace=%s, top_k=%d",
            index_name,
            namespace,
            top_k,
        )

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
        namespace: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Search Pinecone for the top_k most similar chunks to the query.

        Args:
            query: Natural language search query.
            top_k: Override the default top_k.
            metadata_filter: Pinecone metadata filter dict (e.g., {"source": {"$eq": "..."}}).
            namespace: Override the default namespace.

        Returns:
            List of RetrievedChunk objects sorted by descending score.
        """
        k = top_k or self.top_k
        ns = namespace or self.namespace

        if not query or not query.strip():
            logger.warning("Empty query passed to retriever, returning empty results.")
            return []

        # Embed the query
        logger.debug("Embedding query for retrieval: '%s'", query[:80])
        embeddings = await embed_texts(
            texts=[query],
            api_key=self._openai_api_key,
        )
        if not embeddings:
            logger.error("Failed to embed query.")
            return []

        query_vector = embeddings[0]

        # Query Pinecone
        query_params: dict[str, Any] = {
            "vector": query_vector,
            "top_k": k,
            "namespace": ns,
            "include_metadata": True,
            "include_values": False,
        }
        if metadata_filter:
            query_params["filter"] = metadata_filter

        try:
            response = self._index.query(**query_params)
        except Exception as exc:
            logger.error("Pinecone query failed: %s", exc)
            raise

        # Parse results
        chunks: list[RetrievedChunk] = []
        for match in response.matches:
            metadata = match.metadata or {}
            text = metadata.pop("text", "") if "text" in metadata else metadata.get("chunk_text", "")

            chunks.append(
                RetrievedChunk(
                    id=match.id,
                    text=text,
                    score=float(match.score),
                    metadata=metadata,
                )
            )

        logger.debug("Retrieved %d chunks for query (top score: %.4f)", len(chunks), chunks[0].score if chunks else 0)
        return chunks

    async def search_with_embedding(
        self,
        query_embedding: list[float],
        top_k: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
        namespace: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Search Pinecone using a pre-computed query embedding.

        Useful when the embedding is already cached.

        Args:
            query_embedding: Pre-computed query vector.
            top_k: Override the default top_k.
            metadata_filter: Pinecone metadata filter.
            namespace: Override the default namespace.

        Returns:
            List of RetrievedChunk objects.
        """
        k = top_k or self.top_k
        ns = namespace or self.namespace

        query_params: dict[str, Any] = {
            "vector": query_embedding,
            "top_k": k,
            "namespace": ns,
            "include_metadata": True,
            "include_values": False,
        }
        if metadata_filter:
            query_params["filter"] = metadata_filter

        try:
            response = self._index.query(**query_params)
        except Exception as exc:
            logger.error("Pinecone query with embedding failed: %s", exc)
            raise

        chunks: list[RetrievedChunk] = []
        for match in response.matches:
            metadata = match.metadata or {}
            text = metadata.pop("text", "") if "text" in metadata else metadata.get("chunk_text", "")

            chunks.append(
                RetrievedChunk(
                    id=match.id,
                    text=text,
                    score=float(match.score),
                    metadata=metadata,
                )
            )

        return chunks
