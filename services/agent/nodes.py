"""
LangGraph node functions for Pythia agent.

Implements 4 nodes:
- retrieve_node: Pinecone search + reranking
- reason_node: Claude LLM reasoning with tool-call detection
- tool_node: MCP tool dispatch
- synthesize_node: Final answer generation with citations
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from typing import Any

import anthropic

from services.retrieval.reranker import CohereReranker
from services.retrieval.retriever import PineconeRetriever, RetrievedChunk

from .prompts import SYSTEM_PROMPT, build_reason_prompt, build_synthesize_prompt
from .state import AgentState, ToolCall, ToolResult
from .tools import dispatch_tool

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 5


def _get_retriever() -> PineconeRetriever:
    """Lazily create a PineconeRetriever (reads env vars)."""
    return PineconeRetriever(
        index_name=os.environ.get("PINECONE_INDEX_NAME", "pythia-docs"),
        namespace=os.environ.get("PINECONE_NAMESPACE", "docs"),
        top_k=20,
    )


def _get_reranker() -> CohereReranker:
    """Lazily create a CohereReranker."""
    return CohereReranker(top_n=5)


def _get_anthropic_client() -> anthropic.AsyncAnthropic:
    """Create an async Anthropic client."""
    return anthropic.AsyncAnthropic()


def _parse_tool_calls(llm_text: str) -> list[ToolCall]:
    """
    Extract tool_call JSON blocks from LLM output.

    Looks for <tool_call>...</tool_call> blocks containing JSON.
    """
    tool_calls: list[ToolCall] = []
    pattern = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

    for match in pattern.finditer(llm_text):
        try:
            parsed = json.loads(match.group(1))
            tool_call: ToolCall = {
                "tool_name": parsed.get("tool_name", ""),
                "arguments": parsed.get("arguments", {}),
                "call_id": parsed.get("call_id", str(uuid.uuid4())[:8]),
            }
            if tool_call["tool_name"]:
                tool_calls.append(tool_call)
        except json.JSONDecodeError as exc:
            logger.warning("Failed to parse tool_call JSON block: %s. Error: %s", match.group(1)[:100], exc)

    return tool_calls


def _parse_reasoning(llm_text: str) -> str:
    """Extract the reasoning block from LLM output."""
    match = re.search(r"<reasoning>(.*?)</reasoning>", llm_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Fall back to everything before any tool_call or action tag
    fallback = re.sub(r"<tool_call>.*?</tool_call>", "", llm_text, flags=re.DOTALL)
    fallback = re.sub(r"<action>.*?</action>", "", fallback, flags=re.DOTALL)
    return fallback.strip()


def _should_answer(llm_text: str) -> bool:
    """Check if the LLM output contains <action>ANSWER</action>."""
    return bool(re.search(r"<action>\s*ANSWER\s*</action>", llm_text, re.IGNORECASE))


# ---------------------------------------------------------------------------
# Node implementations
# ---------------------------------------------------------------------------


async def retrieve_node(state: AgentState) -> AgentState:
    """
    Retrieve relevant chunks from Pinecone and rerank them.

    Updates: retrieved_chunks
    """
    query = state["query"]
    namespace = state.get("namespace", "docs")
    top_k = state.get("top_k", 20)

    logger.info("[retrieve_node] Retrieving for query: '%s'", query[:80])

    retriever = _get_retriever()
    reranker = _get_reranker()

    try:
        raw_chunks = await retriever.search(
            query=query,
            top_k=top_k,
            namespace=namespace,
        )
        logger.info("[retrieve_node] Retrieved %d raw chunks.", len(raw_chunks))
    except Exception as exc:
        logger.error("[retrieve_node] Retrieval failed: %s", exc)
        raw_chunks = []

    # Rerank to top 5
    if raw_chunks:
        try:
            ranked = reranker.rerank(query=query, chunks=raw_chunks, top_n=5)
            # Convert RankedChunk → RetrievedChunk (they are compatible dicts)
            chunks: list[RetrievedChunk] = [
                RetrievedChunk(
                    id=rc.id,
                    text=rc.text,
                    score=rc.rerank_score,
                    metadata=rc.metadata,
                )
                for rc in ranked
            ]
        except Exception as exc:
            logger.warning("[retrieve_node] Reranking failed, using raw: %s", exc)
            chunks = raw_chunks[:5]
    else:
        chunks = []

    logger.info("[retrieve_node] Final chunk count after reranking: %d", len(chunks))

    return {
        **state,
        "retrieved_chunks": chunks,
    }


async def reason_node(state: AgentState) -> AgentState:
    """
    LLM reasoning step: analyze retrieved chunks and decide next action.

    Updates: reasoning, tool_calls, iterations
    """
    query = state["query"]
    retrieved_chunks = state.get("retrieved_chunks", [])
    reasoning_so_far = state.get("reasoning", "")
    tool_results = state.get("tool_results", [])
    iterations = state.get("iterations", 0)

    logger.info("[reason_node] Iteration %d, chunks=%d", iterations, len(retrieved_chunks))

    # Build the prompt
    prompt = build_reason_prompt(
        query=query,
        retrieved_chunks=retrieved_chunks,
        reasoning_so_far=reasoning_so_far,
        tool_results=tool_results,
        iterations=iterations,
    )

    client = _get_anthropic_client()

    try:
        # Use prompt caching for the system prompt (static content)
        response = await client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2048,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": prompt}],
        )

        llm_output = response.content[0].text if response.content else ""
        logger.debug("[reason_node] LLM output (first 200 chars): %s", llm_output[:200])

    except anthropic.APIError as exc:
        logger.error("[reason_node] Claude API error: %s", exc)
        # Return state with no tool calls so graph routes to synthesize
        return {
            **state,
            "reasoning": f"Error during reasoning: {exc}",
            "tool_calls": [],
            "iterations": iterations + 1,
        }

    # Parse the LLM response
    reasoning = _parse_reasoning(llm_output)
    tool_calls = _parse_tool_calls(llm_output)

    # If max iterations hit, force answer regardless
    if iterations >= MAX_ITERATIONS - 1:
        logger.info("[reason_node] Max iterations reached, forcing ANSWER.")
        tool_calls = []

    # Accumulate reasoning
    accumulated_reasoning = (
        f"{reasoning_so_far}\n\n[Iteration {iterations + 1}]\n{reasoning}"
        if reasoning_so_far
        else reasoning
    )

    return {
        **state,
        "reasoning": accumulated_reasoning,
        "tool_calls": tool_calls,
        "iterations": iterations + 1,
    }


async def tool_node(state: AgentState) -> AgentState:
    """
    Dispatch MCP tool calls and collect results.

    Updates: tool_results
    """
    tool_calls: list[ToolCall] = state.get("tool_calls", [])
    existing_results: list[ToolResult] = state.get("tool_results", [])

    if not tool_calls:
        logger.warning("[tool_node] No tool calls to dispatch.")
        return state

    logger.info("[tool_node] Dispatching %d tool call(s).", len(tool_calls))

    new_results: list[ToolResult] = []
    for call in tool_calls:
        tool_name = call["tool_name"]
        arguments = call["arguments"]
        call_id = call["call_id"]

        logger.info("[tool_node] Calling tool '%s' (id=%s)", tool_name, call_id)

        try:
            result = await dispatch_tool(tool_name, arguments)
            new_results.append(
                ToolResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    result=result,
                    error=None,
                )
            )
        except Exception as exc:
            logger.error("[tool_node] Tool '%s' failed: %s", tool_name, exc)
            new_results.append(
                ToolResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    result=None,
                    error=str(exc),
                )
            )

    all_results = existing_results + new_results

    return {
        **state,
        "tool_results": all_results,
        "tool_calls": [],  # Clear pending calls after dispatch
    }


async def synthesize_node(state: AgentState) -> AgentState:
    """
    Generate the final answer with citations.

    Updates: final_answer
    """
    query = state["query"]
    retrieved_chunks = state.get("retrieved_chunks", [])
    reasoning = state.get("reasoning", "")
    tool_results = state.get("tool_results", [])

    logger.info("[synthesize_node] Generating final answer for: '%s'", query[:80])

    # Build synthesis prompt
    prompt = build_synthesize_prompt(
        query=query,
        retrieved_chunks=retrieved_chunks,
        reasoning=reasoning,
        tool_results=tool_results,
    )

    client = _get_anthropic_client()

    try:
        response = await client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=4096,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": prompt}],
        )

        final_answer = response.content[0].text if response.content else ""

        logger.info(
            "[synthesize_node] Generated answer (%d chars).", len(final_answer)
        )

    except anthropic.APIError as exc:
        logger.error("[synthesize_node] Claude API error during synthesis: %s", exc)
        final_answer = (
            f"I encountered an error while generating the response: {exc}\n\n"
            f"Based on the retrieved context, here is what I found:\n"
            + "\n\n".join(
                f"[Source {i+1}] {c.heading}: {c.text[:200]}..."
                for i, c in enumerate(retrieved_chunks)
            )
        )

    return {
        **state,
        "final_answer": final_answer,
    }


# ---------------------------------------------------------------------------
# Conditional edge function
# ---------------------------------------------------------------------------


def should_use_tool(state: AgentState) -> str:
    """
    Conditional edge: route to 'tool' if there are pending tool calls,
    route to 'synthesize' otherwise.

    Also enforces max iterations guard.
    """
    tool_calls = state.get("tool_calls", [])
    iterations = state.get("iterations", 0)

    if iterations >= MAX_ITERATIONS:
        logger.info("[edge] Max iterations (%d) reached → synthesize", MAX_ITERATIONS)
        return "synthesize"

    if tool_calls:
        logger.info("[edge] %d tool call(s) pending → tool", len(tool_calls))
        return "tool"

    logger.info("[edge] No tool calls → synthesize")
    return "synthesize"
