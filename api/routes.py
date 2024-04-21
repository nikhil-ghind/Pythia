"""
FastAPI route handlers for Pythia API.

Routes:
    POST /search  — run the agent pipeline, return answer + sources
    GET  /health  — service health check
    GET  /metrics — Prometheus metrics (plain text)
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from services.agent.graph import run_agent
from services.ingest.embedder import embed_texts
from services.retrieval.retriever import RetrievedChunk

from .schemas import ChunkResult, ErrorResponse, HealthStatus, SearchRequest, SearchResponse

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# POST /search
# ---------------------------------------------------------------------------


@router.post(
    "/search",
    response_model=SearchResponse,
    summary="Search documentation and get an AI-generated answer",
    responses={
        200: {"model": SearchResponse},
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def search(request_body: SearchRequest, request: Request) -> SearchResponse:
    """
    Run the Pythia agent pipeline for a search query.

    1. Checks semantic cache (if use_cache=True)
    2. Runs LangGraph agent: retrieve → reason → [tool | synthesize]
    3. Stores result in cache
    4. Returns answer + source chunks + trace metadata
    """
    trace_id = getattr(request.state, "trace_id", str(uuid.uuid4()))
    start_time = time.monotonic()

    # Get app state dependencies
    app = request.app
    cache = getattr(app.state, "cache", None)
    metrics = getattr(app.state, "metrics", None)
    langfuse = getattr(app.state, "langfuse", None)

    query = request_body.query
    namespace = request_body.namespace
    top_k = request_body.top_k
    use_cache = request_body.use_cache

    # ---- Semantic Cache Lookup ----
    cached_response: dict[str, Any] | None = None
    if use_cache and cache:
        try:
            query_embeddings = await embed_texts(texts=[query])
            query_embedding = query_embeddings[0] if query_embeddings else None

            if query_embedding:
                request.state.query_embedding = query_embedding  # Store for cache set later
                cached_response = await cache.get(query_embedding)

                if cached_response:
                    if metrics:
                        metrics["cache_hit_total"].inc()

                    latency_ms = (time.monotonic() - start_time) * 1000

                    logger.info(
                        "Cache hit for query: '%s' (trace_id=%s, latency=%.1fms)",
                        query[:60],
                        trace_id,
                        latency_ms,
                    )

                    # Rebuild response with updated trace/latency
                    return SearchResponse(
                        answer=cached_response.get("answer", ""),
                        sources=[ChunkResult(**s) for s in cached_response.get("sources", [])],
                        latency_ms=round(latency_ms, 2),
                        trace_id=trace_id,
                        cached=True,
                        iterations=cached_response.get("iterations", 0),
                    )
        except Exception as exc:
            logger.warning("Cache lookup failed (non-fatal): %s", exc)

    # ---- Run Agent Pipeline ----
    if metrics:
        metrics["search_requests_total"].inc()

    try:
        agent_result = await run_agent(
            query=query,
            namespace=namespace,
            top_k=top_k,
            trace_id=trace_id,
        )
    except Exception as exc:
        logger.error("Agent pipeline failed for trace_id=%s: %s", trace_id, exc)
        raise HTTPException(
            status_code=500,
            detail={"error": "agent_error", "message": str(exc), "trace_id": trace_id},
        )

    latency_ms = (time.monotonic() - start_time) * 1000

    # Record latency metric
    if metrics:
        metrics["search_latency_seconds"].observe(latency_ms / 1000.0)

    # Build source chunks
    retrieved_chunks: list[RetrievedChunk] = agent_result.get("retrieved_chunks", [])
    sources = [
        ChunkResult(
            text=chunk.text,
            source=chunk.source or "",
            score=round(chunk.score, 4),
            heading=chunk.heading or "",
            chunk_index=chunk.metadata.get("chunk_index", 0),
        )
        for chunk in retrieved_chunks
    ]

    final_answer: str = agent_result.get("final_answer", "")
    iterations: int = agent_result.get("iterations", 0)

    response = SearchResponse(
        answer=final_answer,
        sources=sources,
        latency_ms=round(latency_ms, 2),
        trace_id=trace_id,
        cached=False,
        iterations=iterations,
    )

    # ---- Store in Cache ----
    if use_cache and cache and hasattr(request.state, "query_embedding"):
        try:
            cache_payload = {
                "answer": final_answer,
                "sources": [s.model_dump() for s in sources],
                "iterations": iterations,
            }
            await cache.set(request.state.query_embedding, cache_payload)
        except Exception as exc:
            logger.warning("Cache set failed (non-fatal): %s", exc)

    # ---- LangFuse Span ----
    langfuse_trace = getattr(request.state, "langfuse_trace", None)
    if langfuse_trace:
        try:
            langfuse_trace.update(
                output={
                    "answer_length": len(final_answer),
                    "sources_count": len(sources),
                    "iterations": iterations,
                },
                metadata={
                    "latency_ms": round(latency_ms, 2),
                    "namespace": namespace,
                    "top_k": top_k,
                    "cached": False,
                },
            )
        except Exception as exc:
            logger.warning("LangFuse trace update failed (non-fatal): %s", exc)

    logger.info(
        "Search complete: query='%s', latency=%.1fms, iterations=%d, sources=%d (trace_id=%s)",
        query[:60],
        latency_ms,
        iterations,
        len(sources),
        trace_id,
    )

    return response


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


@router.get(
    "/health",
    response_model=HealthStatus,
    summary="Health check for all dependent services",
)
async def health(request: Request) -> HealthStatus:
    """
    Check the health of Pythia and its dependencies.

    Returns:
        HealthStatus with per-service status and overall health.
    """
    app = request.app
    services: dict[str, str] = {}

    # Check Redis
    redis_client = getattr(app.state, "redis", None)
    if redis_client:
        try:
            await redis_client.ping()
            services["redis"] = "healthy"
        except Exception as exc:
            services["redis"] = f"unhealthy: {exc}"
    else:
        services["redis"] = "not_configured"

    # Check Pinecone (light check via index stats)
    try:
        from pinecone import Pinecone
        import os
        pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY", ""))
        index_name = os.environ.get("PINECONE_INDEX_NAME", "pythia-docs")
        index = pc.Index(index_name)
        stats = index.describe_index_stats()
        services["pinecone"] = f"healthy (vectors={stats.total_vector_count})"
    except Exception as exc:
        services["pinecone"] = f"unhealthy: {str(exc)[:100]}"

    # Check LangFuse
    langfuse = getattr(app.state, "langfuse", None)
    if langfuse:
        services["langfuse"] = "healthy"
    else:
        services["langfuse"] = "not_configured"

    # Determine overall status
    unhealthy = [name for name, status in services.items() if "unhealthy" in status]
    overall = "degraded" if unhealthy else "healthy"

    return HealthStatus(
        status=overall,
        services=services,
        version="1.0.0",
    )


# ---------------------------------------------------------------------------
# GET /metrics
# ---------------------------------------------------------------------------


@router.get(
    "/metrics",
    response_class=PlainTextResponse,
    summary="Prometheus metrics endpoint",
    include_in_schema=False,
)
async def metrics() -> PlainTextResponse:
    """Expose Prometheus metrics in plain text format."""
    return PlainTextResponse(
        content=generate_latest().decode("utf-8"),
        media_type=CONTENT_TYPE_LATEST,
    )
