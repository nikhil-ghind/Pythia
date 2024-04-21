"""
FastAPI middleware for Pythia API.

Provides:
- API key authentication (X-API-Key header)
- Redis token-bucket rate limiting (60 req/min per key)
- LangFuse trace context injection per request
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any, Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger(__name__)

# Routes that bypass authentication and rate limiting
PUBLIC_ROUTES = {"/health", "/metrics", "/docs", "/openapi.json", "/redoc"}

RATE_LIMIT_REQUESTS = 60   # requests
RATE_LIMIT_WINDOW = 60     # seconds
TOKEN_BUCKET_CAPACITY = 60
TOKEN_BUCKET_REFILL_RATE = 1.0  # tokens per second


def _get_api_keys() -> set[str]:
    """
    Load valid API keys from environment.

    Reads PYTHIA_API_KEYS as a comma-separated list.
    Falls back to PYTHIA_API_KEY (single key) for backward compatibility.
    """
    keys_env = os.environ.get("PYTHIA_API_KEYS", "")
    if keys_env:
        return {k.strip() for k in keys_env.split(",") if k.strip()}

    single_key = os.environ.get("PYTHIA_API_KEY", "")
    if single_key:
        return {single_key}

    # In development mode (no keys set), allow all requests
    if os.environ.get("PYTHIA_ENV", "production") == "development":
        logger.warning("No API keys configured — running in open-access development mode.")
        return set()

    raise RuntimeError("No API keys configured. Set PYTHIA_API_KEYS or PYTHIA_API_KEY.")


class AuthRateLimitMiddleware(BaseHTTPMiddleware):
    """
    Combined authentication and rate limiting middleware.

    Authentication:
        Checks for X-API-Key header against configured valid keys.
        Returns 401 if missing, 403 if invalid.

    Rate Limiting:
        Token bucket algorithm per API key in Redis.
        Returns 429 if rate limit exceeded.

    LangFuse Tracing:
        Injects a trace_id into request.state for downstream use.
        Records request/response metadata in LangFuse.
    """

    def __init__(self, app, redis_client=None, langfuse_client=None) -> None:
        super().__init__(app)
        self._redis = redis_client
        self._langfuse = langfuse_client
        self._api_keys = _get_api_keys()
        self._dev_mode = not self._api_keys
        logger.info(
            "AuthRateLimitMiddleware initialized (dev_mode=%s, keys=%d)",
            self._dev_mode,
            len(self._api_keys),
        )

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Skip auth/rate-limit for public routes
        if request.url.path in PUBLIC_ROUTES:
            return await call_next(request)

        # Generate trace ID for this request
        trace_id = str(uuid.uuid4())
        request.state.trace_id = trace_id
        start_time = time.monotonic()

        # ---- Authentication ----
        api_key = request.headers.get("X-API-Key", "")

        if not self._dev_mode:
            if not api_key:
                return JSONResponse(
                    status_code=401,
                    content={
                        "error": "unauthorized",
                        "message": "Missing X-API-Key header.",
                        "trace_id": trace_id,
                    },
                )
            if api_key not in self._api_keys:
                logger.warning("Invalid API key attempt (trace_id=%s)", trace_id)
                return JSONResponse(
                    status_code=403,
                    content={
                        "error": "forbidden",
                        "message": "Invalid API key.",
                        "trace_id": trace_id,
                    },
                )

        # ---- Rate Limiting ----
        if self._redis and api_key:
            allowed, remaining = await self._check_rate_limit(api_key)
            if not allowed:
                logger.warning(
                    "Rate limit exceeded for key=%s... (trace_id=%s)",
                    api_key[:8],
                    trace_id,
                )
                return JSONResponse(
                    status_code=429,
                    headers={
                        "Retry-After": str(RATE_LIMIT_WINDOW),
                        "X-RateLimit-Limit": str(RATE_LIMIT_REQUESTS),
                        "X-RateLimit-Remaining": "0",
                    },
                    content={
                        "error": "rate_limit_exceeded",
                        "message": f"Rate limit of {RATE_LIMIT_REQUESTS} requests/minute exceeded.",
                        "trace_id": trace_id,
                    },
                )

        # ---- LangFuse Trace Start ----
        langfuse_trace = None
        if self._langfuse:
            try:
                langfuse_trace = self._langfuse.trace(
                    id=trace_id,
                    name="api_request",
                    input={
                        "path": request.url.path,
                        "method": request.method,
                    },
                    metadata={
                        "api_key_prefix": api_key[:8] + "..." if api_key else "dev",
                        "user_agent": request.headers.get("User-Agent", ""),
                    },
                )
                request.state.langfuse_trace = langfuse_trace
            except Exception as exc:
                logger.warning("LangFuse trace creation failed (non-fatal): %s", exc)

        # ---- Process Request ----
        response = await call_next(request)

        # ---- LangFuse Trace End ----
        elapsed_ms = (time.monotonic() - start_time) * 1000
        if langfuse_trace:
            try:
                langfuse_trace.update(
                    output={"status_code": response.status_code},
                    metadata={"latency_ms": round(elapsed_ms, 2)},
                )
            except Exception as exc:
                logger.warning("LangFuse trace update failed (non-fatal): %s", exc)

        # Add trace ID to response headers
        response.headers["X-Trace-ID"] = trace_id
        response.headers["X-Latency-Ms"] = str(round(elapsed_ms, 2))

        return response

    async def _check_rate_limit(self, api_key: str) -> tuple[bool, int]:
        """
        Token bucket rate limiter using Redis.

        Uses a sliding window approach:
        - Key: pythia:rl:{api_key_hash}
        - Value: (tokens, last_refill_timestamp)
        - Refill rate: TOKEN_BUCKET_REFILL_RATE tokens/second
        - Capacity: TOKEN_BUCKET_CAPACITY tokens

        Returns:
            (allowed, remaining_tokens)
        """
        import hashlib

        key_hash = hashlib.sha256(api_key.encode()).hexdigest()[:16]
        redis_key = f"pythia:rl:{key_hash}"
        now = time.time()

        try:
            pipe = self._redis.pipeline()
            pipe.hgetall(redis_key)
            results = await pipe.execute()

            bucket_data = results[0]

            if bucket_data:
                tokens = float(bucket_data.get("tokens", TOKEN_BUCKET_CAPACITY))
                last_refill = float(bucket_data.get("last_refill", now))
            else:
                tokens = TOKEN_BUCKET_CAPACITY
                last_refill = now

            # Refill tokens based on elapsed time
            elapsed = now - last_refill
            tokens = min(
                TOKEN_BUCKET_CAPACITY,
                tokens + elapsed * TOKEN_BUCKET_REFILL_RATE,
            )

            if tokens < 1:
                # Save updated state
                await self._redis.hset(
                    redis_key,
                    mapping={"tokens": str(tokens), "last_refill": str(now)},
                )
                await self._redis.expire(redis_key, RATE_LIMIT_WINDOW * 2)
                return False, 0

            # Consume a token
            tokens -= 1
            await self._redis.hset(
                redis_key,
                mapping={"tokens": str(tokens), "last_refill": str(now)},
            )
            await self._redis.expire(redis_key, RATE_LIMIT_WINDOW * 2)

            return True, int(tokens)

        except Exception as exc:
            logger.warning("Rate limit check error (allowing request): %s", exc)
            return True, TOKEN_BUCKET_CAPACITY
