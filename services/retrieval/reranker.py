"""
Cohere reranker for Pythia retrieval pipeline.

Uses Cohere's rerank endpoint (rerank-english-v3.0) with fallback
to score-based truncation if Cohere is unavailable or not configured.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

from .retriever import RetrievedChunk

logger = logging.getLogger(__name__)

DEFAULT_TOP_N = 5
COHERE_RERANK_MODEL = "rerank-english-v3.0"


@dataclass
class RankedChunk:
    """A chunk after reranking, with both original and rerank scores."""

    id: str
    text: str
    score: float
    rerank_score: float
    rank: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        return self.metadata.get("source", "")

    @property
    def heading(self) -> str:
        return self.metadata.get("heading", "")

    @classmethod
    def from_retrieved(cls, chunk: RetrievedChunk, rerank_score: float, rank: int) -> "RankedChunk":
        return cls(
            id=chunk.id,
            text=chunk.text,
            score=chunk.score,
            rerank_score=rerank_score,
            rank=rank,
            metadata=chunk.metadata,
        )


class CohereReranker:
    """
    Reranker using Cohere's rerank API.

    Falls back to score-based truncation if:
    - COHERE_API_KEY is not set
    - cohere package is not installed
    - Cohere API call fails
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = COHERE_RERANK_MODEL,
        top_n: int = DEFAULT_TOP_N,
    ) -> None:
        self.model = model
        self.top_n = top_n
        self._api_key = api_key or os.environ.get("COHERE_API_KEY", "")
        self._client = None

        if self._api_key:
            try:
                import cohere  # type: ignore[import]
                self._client = cohere.Client(api_key=self._api_key)
                logger.info("CohereReranker initialized with model '%s'.", model)
            except ImportError:
                logger.warning(
                    "cohere package not installed. Install with: pip install cohere. "
                    "Falling back to score-based truncation."
                )
        else:
            logger.info(
                "COHERE_API_KEY not set. CohereReranker will use score-based fallback."
            )

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_n: int | None = None,
    ) -> list[RankedChunk]:
        """
        Rerank retrieved chunks by relevance to the query.

        Uses Cohere's neural reranker if available, otherwise falls back
        to selecting the top_n chunks by their original Pinecone scores.

        Args:
            query: The user's search query.
            chunks: List of RetrievedChunk objects from Pinecone.
            top_n: Number of top chunks to return (default: self.top_n).

        Returns:
            List of RankedChunk objects sorted by rerank score (descending).
        """
        n = top_n or self.top_n

        if not chunks:
            return []

        if self._client is not None:
            return self._cohere_rerank(query, chunks, n)
        else:
            return self._score_fallback(chunks, n)

    def _cohere_rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_n: int,
    ) -> list[RankedChunk]:
        """Use Cohere rerank API."""
        import cohere  # type: ignore[import]

        documents = [chunk.text for chunk in chunks]

        try:
            response = self._client.rerank(
                model=self.model,
                query=query,
                documents=documents,
                top_n=top_n,
                return_documents=False,
            )

            ranked: list[RankedChunk] = []
            for rank_idx, result in enumerate(response.results):
                original_chunk = chunks[result.index]
                ranked.append(
                    RankedChunk.from_retrieved(
                        chunk=original_chunk,
                        rerank_score=float(result.relevance_score),
                        rank=rank_idx,
                    )
                )

            logger.debug(
                "Cohere reranked %d → %d chunks. Top score: %.4f",
                len(chunks),
                len(ranked),
                ranked[0].rerank_score if ranked else 0,
            )
            return ranked

        except cohere.errors.TooManyRequestsError as exc:
            logger.warning("Cohere rate limit hit, falling back to score truncation: %s", exc)
            return self._score_fallback(chunks, top_n)
        except Exception as exc:
            logger.warning("Cohere rerank failed (%s), falling back to score truncation.", exc)
            return self._score_fallback(chunks, top_n)

    def _score_fallback(
        self,
        chunks: list[RetrievedChunk],
        top_n: int,
    ) -> list[RankedChunk]:
        """
        Fallback: sort by original Pinecone cosine score, take top_n.

        This preserves ordering quality from dense retrieval when
        Cohere reranking is unavailable.
        """
        sorted_chunks = sorted(chunks, key=lambda c: c.score, reverse=True)[:top_n]

        ranked: list[RankedChunk] = []
        for rank_idx, chunk in enumerate(sorted_chunks):
            ranked.append(
                RankedChunk.from_retrieved(
                    chunk=chunk,
                    rerank_score=chunk.score,  # use original score as proxy
                    rank=rank_idx,
                )
            )

        logger.debug(
            "Score-fallback: selected top %d chunks from %d (top score: %.4f).",
            len(ranked),
            len(chunks),
            ranked[0].rerank_score if ranked else 0,
        )
        return ranked
