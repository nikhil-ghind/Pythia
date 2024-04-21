"""
Pydantic models for Pythia API request/response schemas.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class SearchRequest(BaseModel):
    """Request body for POST /search."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="The search query (max 500 characters).",
        examples=["How do I set up authentication with FastAPI?"],
    )
    namespace: str = Field(
        default="docs",
        max_length=64,
        description="Pinecone namespace to search within.",
        examples=["docs"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of source chunks to return (1-20).",
        examples=[5],
    )
    use_cache: bool = Field(
        default=True,
        description="Whether to check and populate the semantic cache.",
        examples=[True],
    )

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v.strip()


class ChunkResult(BaseModel):
    """A single retrieved documentation chunk with relevance score."""

    text: str = Field(
        ...,
        description="The chunk text content.",
    )
    source: str = Field(
        ...,
        description="Source URL or file path.",
    )
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Relevance score (0-1).",
    )
    heading: str = Field(
        default="",
        description="Section heading for context.",
    )
    chunk_index: int = Field(
        default=0,
        description="Position within the source document.",
    )


class SearchResponse(BaseModel):
    """Response body for POST /search."""

    answer: str = Field(
        ...,
        description="The synthesized answer from the agent.",
    )
    sources: list[ChunkResult] = Field(
        default_factory=list,
        description="Retrieved documentation chunks used to generate the answer.",
    )
    latency_ms: float = Field(
        ...,
        ge=0.0,
        description="End-to-end request latency in milliseconds.",
    )
    trace_id: str = Field(
        ...,
        description="LangFuse trace ID for debugging and observability.",
    )
    cached: bool = Field(
        default=False,
        description="Whether this response was served from the semantic cache.",
    )
    iterations: int = Field(
        default=0,
        description="Number of reasoning iterations the agent performed.",
    )


class HealthStatus(BaseModel):
    """Response for GET /health."""

    status: str = Field(..., description="Overall health status: 'healthy' or 'degraded'.")
    services: dict[str, str] = Field(
        default_factory=dict,
        description="Status of each dependent service.",
    )
    version: str = Field(default="1.0.0", description="API version.")


class ErrorResponse(BaseModel):
    """Standard error response body."""

    error: str = Field(..., description="Error type/code.")
    message: str = Field(..., description="Human-readable error message.")
    trace_id: str = Field(default="", description="Trace ID for debugging.")
    details: dict[str, Any] = Field(default_factory=dict, description="Additional error details.")
