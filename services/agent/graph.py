"""
LangGraph StateGraph definition for Pythia agent.

Graph topology:
    START → retrieve → reason → [tool | synthesize] → END
                          ↑         |
                          └─────────┘ (tool loops back to reason)

Max iterations guard: after 5 reason→tool cycles, forces synthesize.
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.graph import END, START, StateGraph

from .nodes import reason_node, retrieve_node, should_use_tool, synthesize_node, tool_node
from .state import AgentState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def build_graph() -> StateGraph:
    """
    Build and compile the Pythia agent StateGraph.

    Returns:
        Compiled LangGraph StateGraph ready for invocation.
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("reason", reason_node)
    graph.add_node("tool", tool_node)
    graph.add_node("synthesize", synthesize_node)

    # Entry point: always start with retrieve
    graph.add_edge(START, "retrieve")

    # retrieve → reason (always)
    graph.add_edge("retrieve", "reason")

    # reason → conditional: tool or synthesize
    graph.add_conditional_edges(
        "reason",
        should_use_tool,
        {
            "tool": "tool",
            "synthesize": "synthesize",
        },
    )

    # tool → reason (loop back for multi-step reasoning)
    graph.add_edge("tool", "reason")

    # synthesize → END
    graph.add_edge("synthesize", END)

    compiled = graph.compile()
    logger.info("Pythia agent graph compiled successfully.")
    return compiled


# Singleton compiled graph — initialized on first use
_compiled_graph: StateGraph | None = None


def get_graph() -> StateGraph:
    """Return the singleton compiled graph, building it if needed."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


async def run_agent(
    query: str,
    namespace: str = "docs",
    top_k: int = 20,
    trace_id: str = "",
) -> dict[str, Any]:
    """
    Run the Pythia agent for a given query.

    Args:
        query: The user's search query.
        namespace: Pinecone namespace to search.
        top_k: Number of chunks to retrieve.
        trace_id: LangFuse trace ID for observability.

    Returns:
        Final AgentState dict with 'final_answer', 'retrieved_chunks', etc.
    """
    import uuid as _uuid

    graph = get_graph()

    initial_state: AgentState = {
        "query": query,
        "retrieved_chunks": [],
        "reasoning": "",
        "tool_calls": [],
        "tool_results": [],
        "final_answer": "",
        "iterations": 0,
        "namespace": namespace,
        "top_k": top_k,
        "trace_id": trace_id or str(_uuid.uuid4()),
    }

    logger.info("Running Pythia agent for query: '%s' (trace_id=%s)", query[:80], initial_state["trace_id"])

    try:
        final_state = await graph.ainvoke(initial_state)
    except Exception as exc:
        logger.error("Agent graph execution failed: %s", exc)
        raise

    logger.info(
        "Agent complete: answer_length=%d, chunks=%d, iterations=%d",
        len(final_state.get("final_answer", "")),
        len(final_state.get("retrieved_chunks", [])),
        final_state.get("iterations", 0),
    )

    return dict(final_state)
