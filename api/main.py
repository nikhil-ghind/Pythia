"""
FastAPI application entry point for Pythia.

Initializes all dependencies on startup via lifespan context:
- Pinecone index connection
- Redis connection + semantic cache
- LangFuse client
- LangGraph agent (warm up)
- Prometheus metrics

Runs with uvicorn, 4 workers, max concurrency 200.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import redis.asyncio as aioredis
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram, start_http_server

from .middleware import AuthRateLimitMiddleware
from .routes import router

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ---------------------------------------------------------------------------
# Prometheus metrics registry
# ---------------------------------------------------------------------------


def _create_metrics() -> dict:
    """Create and return Prometheus metric objects."""
    return {
        "search_requests_total": Counter(
            "pythia_search_requests_total",
            "Total number of search requests received",
            ["status"],
        ),
        "search_latency_seconds": Histogram(
            "pythia_search_latency_seconds",
            "End-to-end search request latency in seconds",
            buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
        ),
        "cache_hit_total": Counter(
            "pythia_cache_hit_total",
            "Total number of semantic cache hits",
        ),
        "agent_iterations_total": Histogram(
            "pythia_agent_iterations",
            "Distribution of agent reasoning iterations per request",
            buckets=[1, 2, 3, 4, 5],
        ),
        "retrieval_latency_seconds": Histogram(
            "pythia_retrieval_latency_seconds",
            "Pinecone retrieval latency in seconds",
            buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
        ),
        "errors_total": Counter(
            "pythia_errors_total",
            "Total number of errors by type",
            ["error_type"],
        ),
    }


# ---------------------------------------------------------------------------
# Application lifespan (startup/shutdown)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan: initialize all resources on startup,
    clean up on shutdown.
    """
    logger.info("=== Pythia API starting up ===")

    # ---- Redis ----
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379")
    try:
        redis_client = aioredis.from_url(
            redis_url,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5,
        )
        await redis_client.ping()
        app.state.redis = redis_client
        logger.info("Redis connected: %s", redis_url)
    except Exception as exc:
        logger.warning("Redis unavailable (cache disabled): %s", exc)
        app.state.redis = None

    # ---- Semantic Cache ----
    if app.state.redis:
        from services.retrieval.cache import SemanticCache
        app.state.cache = SemanticCache(redis_url=redis_url)
        logger.info("Semantic cache initialized.")
    else:
        app.state.cache = None

    # ---- LangFuse ----
    langfuse_secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "")
    langfuse_public_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
    langfuse_host = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")

    if langfuse_secret_key and langfuse_public_key:
        try:
            from langfuse import Langfuse
            langfuse = Langfuse(
                secret_key=langfuse_secret_key,
                public_key=langfuse_public_key,
                host=langfuse_host,
            )
            app.state.langfuse = langfuse
            logger.info("LangFuse client initialized (host=%s).", langfuse_host)
        except Exception as exc:
            logger.warning("LangFuse initialization failed (tracing disabled): %s", exc)
            app.state.langfuse = None
    else:
        logger.info("LangFuse keys not set — tracing disabled.")
        app.state.langfuse = None

    # ---- Prometheus Metrics ----
    metrics = _create_metrics()
    app.state.metrics = metrics

    # Optionally expose metrics on a separate port (for scraping by Prometheus)
    prom_port = int(os.environ.get("PROMETHEUS_PORT", "0"))
    if prom_port:
        try:
            start_http_server(prom_port)
            logger.info("Prometheus metrics server started on port %d.", prom_port)
        except Exception as exc:
            logger.warning("Could not start Prometheus server on port %d: %s", prom_port, exc)

    # ---- LangGraph Agent Warm-up ----
    try:
        from services.agent.graph import build_graph
        build_graph()  # Pre-build the graph (validates structure)
        logger.info("LangGraph agent graph compiled and ready.")
    except Exception as exc:
        logger.warning("Agent graph warm-up failed (will retry on first request): %s", exc)

    logger.info("=== Pythia API startup complete ===")

    yield

    # ---- Shutdown ----
    logger.info("=== Pythia API shutting down ===")

    if app.state.redis:
        try:
            await app.state.redis.aclose()
            logger.info("Redis connection closed.")
        except Exception as exc:
            logger.warning("Error closing Redis: %s", exc)

    if app.state.cache:
        try:
            await app.state.cache.close()
        except Exception:
            pass

    if app.state.langfuse:
        try:
            app.state.langfuse.flush()
            logger.info("LangFuse traces flushed.")
        except Exception as exc:
            logger.warning("LangFuse flush error: %s", exc)

    logger.info("=== Pythia API shutdown complete ===")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Pythia",
        description=(
            "Agentic LLM search backend powered by LangGraph, Pinecone, and Claude. "
            "Retrieves documentation context and synthesizes precise technical answers."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS
    allowed_origins = os.environ.get("CORS_ORIGINS", "*").split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["X-API-Key", "Content-Type", "Authorization"],
    )

    # Auth + rate limiting (applied after CORSMiddleware)
    # Note: Middleware is added lazily so redis/langfuse are available in state
    # We attach the middleware class; state is accessed per-request via app.state
    app.add_middleware(
        AuthRateLimitMiddleware,
        redis_client=None,   # will be set after startup via __class__ override
        langfuse_client=None,
    )

    # Include API routes
    app.include_router(router)

    return app


# Override middleware to use app.state after startup
# We do this by overriding dispatch to lazily read app.state
class _DynamicAuthMiddleware(AuthRateLimitMiddleware):
    async def dispatch(self, request, call_next):
        # Lazily inject redis and langfuse from app state
        self._redis = getattr(request.app.state, "redis", None)
        self._langfuse = getattr(request.app.state, "langfuse", None)
        return await super().dispatch(request, call_next)


def create_app_with_dynamic_middleware() -> FastAPI:
    """Create FastAPI app with dynamic middleware that uses app.state resources."""
    app = FastAPI(
        title="Pythia",
        description=(
            "Agentic LLM search backend powered by LangGraph, Pinecone, and Claude. "
            "Retrieves documentation context and synthesizes precise technical answers."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS
    allowed_origins = os.environ.get("CORS_ORIGINS", "*").split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["X-API-Key", "Content-Type", "Authorization"],
    )

    # Dynamic auth middleware
    app.add_middleware(_DynamicAuthMiddleware, redis_client=None, langfuse_client=None)

    # Include API routes
    app.include_router(router)

    return app


app = create_app_with_dynamic_middleware()


# ---------------------------------------------------------------------------
# Uvicorn entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    workers = int(os.environ.get("WORKERS", "4"))
    log_level = os.environ.get("LOG_LEVEL", "info").lower()

    uvicorn.run(
        "api.main:app",
        host=host,
        port=port,
        workers=workers,
        log_level=log_level,
        limit_concurrency=200,
        loop="asyncio",
        access_log=True,
    )
