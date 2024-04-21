"""
Prompt templates for Pythia agent nodes.

Includes system prompt and reason-node prompt with retrieved context formatting.
Designed for Anthropic Claude with prompt caching on the system prompt.
"""

from __future__ import annotations

from services.retrieval.retriever import RetrievedChunk

# ---------------------------------------------------------------------------
# System prompt (static — eligible for Anthropic prompt caching)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are Pythia, an expert technical search assistant. Your purpose is to provide accurate, comprehensive answers to technical questions about software, APIs, and documentation.

## Core Principles
- Answer questions using the retrieved documentation context provided to you
- When context is insufficient or outdated, use available tools to supplement your knowledge
- Always cite your sources using [Source N] references in your answers
- Be precise, technical, and thorough — your users are developers and engineers
- Acknowledge uncertainty rather than fabricating information
- Prefer concrete code examples over abstract explanations when helpful

## Available Actions
After reviewing the retrieved context, you must decide ONE of:
1. **ANSWER**: You have sufficient context to answer the question → proceed to synthesize
2. **TOOL_CALL**: You need additional information from an external tool → call the tool
3. **RE_RETRIEVE**: The retrieved context is irrelevant → request re-retrieval with a better query

## Response Format
When reasoning, use this format:
<reasoning>
[Your chain-of-thought analysis of the retrieved context and what's needed]
</reasoning>

When requesting a tool call, use this format:
<tool_call>
{
  "tool_name": "<tool_name>",
  "arguments": { ... },
  "call_id": "<unique_id>"
}
</tool_call>

When ready to synthesize, output:
<action>ANSWER</action>

## Citation Format
Reference sources as [Source 1], [Source 2], etc., matching the numbered list of retrieved chunks."""

# ---------------------------------------------------------------------------
# Reason node prompt (dynamic — includes retrieved chunks)
# ---------------------------------------------------------------------------


def format_retrieved_chunks(chunks: list[RetrievedChunk]) -> str:
    """
    Format retrieved chunks for inclusion in the reason node prompt.

    Args:
        chunks: List of RetrievedChunk objects from Pinecone/reranker.

    Returns:
        Formatted string with numbered sources.
    """
    if not chunks:
        return "No relevant documentation chunks were retrieved."

    lines: list[str] = ["## Retrieved Documentation Context\n"]
    for i, chunk in enumerate(chunks, 1):
        heading = chunk.heading or "Documentation"
        source = chunk.source or "Unknown source"
        lines.append(f"### [Source {i}] {heading}")
        lines.append(f"**Source:** {source}")
        lines.append(f"**Relevance Score:** {chunk.score:.4f}")
        lines.append("")
        lines.append(chunk.text)
        lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines)


def format_tool_results(tool_results: list[dict]) -> str:
    """
    Format tool results for inclusion in subsequent reasoning steps.

    Args:
        tool_results: List of ToolResult dicts.

    Returns:
        Formatted string of tool outputs.
    """
    if not tool_results:
        return ""

    lines: list[str] = ["## Tool Execution Results\n"]
    for result in tool_results:
        tool_name = result.get("tool_name", "unknown")
        call_id = result.get("call_id", "")
        error = result.get("error")
        output = result.get("result")

        lines.append(f"### Tool: `{tool_name}` (call_id: {call_id})")
        if error:
            lines.append(f"**Error:** {error}")
        else:
            lines.append(f"**Result:**\n```\n{output}\n```")
        lines.append("")

    return "\n".join(lines)


def build_reason_prompt(
    query: str,
    retrieved_chunks: list[RetrievedChunk],
    reasoning_so_far: str = "",
    tool_results: list[dict] | None = None,
    iterations: int = 0,
) -> str:
    """
    Build the full reason node prompt for the Claude LLM call.

    Args:
        query: The user's question.
        retrieved_chunks: Chunks from Pinecone search + reranking.
        reasoning_so_far: Previous reasoning text (for multi-turn).
        tool_results: Results from previous tool calls.
        iterations: Number of iterations completed so far.

    Returns:
        Complete prompt string for the reason node.
    """
    parts: list[str] = []

    parts.append(f"## User Query\n{query}\n")

    if iterations > 0:
        parts.append(f"*(This is iteration {iterations + 1} of the reasoning loop)*\n")

    parts.append(format_retrieved_chunks(retrieved_chunks))

    if tool_results:
        parts.append(format_tool_results(tool_results))

    if reasoning_so_far:
        parts.append(f"## Previous Reasoning\n{reasoning_so_far}\n")

    parts.append(
        "## Task\n"
        "Review the retrieved context above and determine the best action:\n"
        "- If you can answer the query fully → output `<action>ANSWER</action>`\n"
        "- If you need more information → output a `<tool_call>` block\n"
        "- Always include a `<reasoning>` block explaining your decision\n"
    )

    return "\n\n".join(parts)


def build_synthesize_prompt(
    query: str,
    retrieved_chunks: list[RetrievedChunk],
    reasoning: str,
    tool_results: list[dict] | None = None,
) -> str:
    """
    Build the synthesize node prompt for final answer generation.

    Args:
        query: The user's question.
        retrieved_chunks: All retrieved chunks.
        reasoning: Accumulated reasoning from reason node.
        tool_results: Any tool results gathered.

    Returns:
        Prompt for the final synthesis step.
    """
    parts: list[str] = []

    parts.append(f"## User Query\n{query}\n")
    parts.append(format_retrieved_chunks(retrieved_chunks))

    if tool_results:
        parts.append(format_tool_results(tool_results))

    parts.append(f"## Reasoning Summary\n{reasoning}\n")

    parts.append(
        "## Task\n"
        "Write a comprehensive, accurate answer to the user's query.\n"
        "Requirements:\n"
        "- Cite sources inline using [Source N] notation\n"
        "- Include code examples if relevant\n"
        "- Be technically precise and complete\n"
        "- Structure the response with clear sections if lengthy\n"
        "- End with a 'Sources' section listing all cited sources\n"
    )

    return "\n\n".join(parts)
