"""
AgentState definition for Pythia LangGraph agent.

Defines the typed state that flows through all nodes in the agent graph.
"""

from __future__ import annotations

from typing import Any, TypedDict

from services.retrieval.retriever import RetrievedChunk


class ToolCall(TypedDict):
    """A tool call requested by the reasoning node."""

    tool_name: str
    arguments: dict[str, Any]
    call_id: str


class ToolResult(TypedDict):
    """The result of a dispatched tool call."""

    call_id: str
    tool_name: str
    result: Any
    error: str | None


class AgentState(TypedDict):
    """
    Full state for the Pythia agent graph.

    Flows through: retrieve → reason → [tool | synthesize]
    """

    # The user's original query
    query: str

    # Chunks retrieved from Pinecone + reranked
    retrieved_chunks: list[RetrievedChunk]

    # LLM reasoning text (scratchpad / chain-of-thought)
    reasoning: str

    # Tool calls requested by the reason node
    tool_calls: list[ToolCall]

    # Results from dispatched tool calls
    tool_results: list[ToolResult]

    # Final synthesized answer (populated by synthesize_node)
    final_answer: str

    # Number of reason→tool→reason loops completed
    iterations: int

    # Optional namespace filter for retrieval
    namespace: str

    # Optional top_k override for retrieval
    top_k: int

    # Trace ID for LangFuse observability
    trace_id: str
