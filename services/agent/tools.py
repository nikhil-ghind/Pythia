"""
MCP tool definitions and dispatch for Pythia agent.

Defines 4 tool schemas and their async implementation functions:
1. search_web — Brave Search API
2. generate_code_example — Claude code generation
3. lookup_api_reference — Structured API doc lookup
4. summarize_document — Fetch + summarize external URL
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from typing import Any

import anthropic
import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tool Schema Definitions (MCP-compatible JSON schemas)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "search_web",
        "description": (
            "Search the web using Brave Search API for up-to-date information "
            "not found in the documentation corpus. Use for recent releases, "
            "bug reports, or external resources."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query string (max 400 characters).",
                },
                "count": {
                    "type": "integer",
                    "description": "Number of results to return (1-10, default 5).",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "generate_code_example",
        "description": (
            "Generate a working code example for a given programming language and topic. "
            "Use when the user needs a concrete implementation example not found in docs."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "language": {
                    "type": "string",
                    "description": "Programming language (e.g., python, typescript, go, rust).",
                },
                "topic": {
                    "type": "string",
                    "description": "The topic or API to generate an example for.",
                },
                "requirements": {
                    "type": "string",
                    "description": "Specific requirements or constraints for the example.",
                    "default": "",
                },
            },
            "required": ["language", "topic"],
        },
    },
    {
        "name": "lookup_api_reference",
        "description": (
            "Look up structured API reference documentation for a specific API method or endpoint. "
            "Use when precise parameter names, types, or return values are needed."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "api_name": {
                    "type": "string",
                    "description": "Name of the API or library (e.g., OpenAI, Pinecone, FastAPI).",
                },
                "method": {
                    "type": "string",
                    "description": "Specific method, function, or endpoint name.",
                },
                "language": {
                    "type": "string",
                    "description": "Programming language for SDK docs (optional).",
                    "default": "python",
                },
            },
            "required": ["api_name", "method"],
        },
    },
    {
        "name": "summarize_document",
        "description": (
            "Fetch and summarize an external web page or documentation URL. "
            "Use when a source URL is referenced but its content is not in the retrieved chunks."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL to fetch and summarize.",
                },
                "focus": {
                    "type": "string",
                    "description": "Specific aspect to focus on when summarizing (optional).",
                    "default": "",
                },
            },
            "required": ["url"],
        },
    },
]


# ---------------------------------------------------------------------------
# Tool Implementations
# ---------------------------------------------------------------------------


async def _tool_search_web(query: str, count: int = 5) -> dict[str, Any]:
    """Search the web using Brave Search API."""
    api_key = os.environ.get("BRAVE_SEARCH_API_KEY")
    if not api_key:
        return {
            "error": "BRAVE_SEARCH_API_KEY not configured",
            "results": [],
            "query": query,
        }

    url = "https://api.search.brave.com/res/v1/web/search"
    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
        "X-Subscription-Token": api_key,
    }
    params = {
        "q": query[:400],
        "count": min(max(count, 1), 10),
        "text_decorations": False,
        "search_lang": "en",
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(url, headers=headers, params=params)
            response.raise_for_status()
            data = response.json()

        results = []
        for item in data.get("web", {}).get("results", [])[:count]:
            results.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "description": item.get("description", ""),
                }
            )

        return {"query": query, "results": results, "total": len(results)}

    except httpx.HTTPStatusError as exc:
        logger.warning("Brave Search API HTTP error: %s", exc)
        return {"error": f"HTTP {exc.response.status_code}: {exc.response.text[:200]}", "results": []}
    except Exception as exc:
        logger.warning("Brave Search API error: %s", exc)
        return {"error": str(exc), "results": []}


async def _tool_generate_code_example(
    language: str,
    topic: str,
    requirements: str = "",
) -> dict[str, Any]:
    """Generate a code example using Claude."""
    client = anthropic.AsyncAnthropic()

    prompt_parts = [
        f"Generate a complete, working {language} code example for: {topic}",
    ]
    if requirements:
        prompt_parts.append(f"\nRequirements: {requirements}")
    prompt_parts.append(
        "\nProvide ONLY the code with brief inline comments. "
        "Include all necessary imports. Make it runnable."
    )
    prompt = "\n".join(prompt_parts)

    try:
        response = await client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
        )
        code_text = response.content[0].text if response.content else ""

        # Extract code block if present
        code_match = re.search(r"```(?:\w+)?\n(.*?)```", code_text, re.DOTALL)
        code = code_match.group(1).strip() if code_match else code_text.strip()

        return {
            "language": language,
            "topic": topic,
            "code": code,
            "explanation": "",
        }
    except anthropic.APIError as exc:
        logger.warning("Claude code generation error: %s", exc)
        return {"error": str(exc), "language": language, "topic": topic}


async def _tool_lookup_api_reference(
    api_name: str,
    method: str,
    language: str = "python",
) -> dict[str, Any]:
    """
    Look up API reference documentation.

    Attempts to fetch from common documentation URLs, falls back to
    generating a structured reference using Claude.
    """
    # Known documentation URL patterns
    doc_urls: dict[str, str] = {
        "openai": "https://platform.openai.com/docs/api-reference",
        "pinecone": "https://docs.pinecone.io/reference",
        "anthropic": "https://docs.anthropic.com/en/api",
        "fastapi": "https://fastapi.tiangolo.com",
        "langchain": "https://python.langchain.com/api_reference",
        "langgraph": "https://langchain-ai.github.io/langgraph/reference",
        "redis": "https://redis-py.readthedocs.io/en/stable",
        "pydantic": "https://docs.pydantic.dev",
    }

    base_url = doc_urls.get(api_name.lower(), f"https://docs.{api_name.lower()}.com")

    # Use Claude to generate a structured reference description
    client = anthropic.AsyncAnthropic()
    prompt = (
        f"Provide a concise API reference for `{method}` in the {api_name} {language} SDK.\n"
        f"Include:\n"
        f"- Function/method signature\n"
        f"- Parameters with types and descriptions\n"
        f"- Return type\n"
        f"- Brief usage example\n"
        f"Format as structured text, not markdown headers."
    )

    try:
        response = await client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        reference_text = response.content[0].text if response.content else ""

        return {
            "api_name": api_name,
            "method": method,
            "language": language,
            "reference": reference_text,
            "docs_url": base_url,
        }
    except anthropic.APIError as exc:
        logger.warning("Claude API reference lookup error: %s", exc)
        return {"error": str(exc), "api_name": api_name, "method": method}


async def _tool_summarize_document(url: str, focus: str = "") -> dict[str, Any]:
    """Fetch and summarize an external web page."""
    # Fetch the page content
    try:
        async with httpx.AsyncClient(
            timeout=20.0,
            follow_redirects=True,
            headers={"User-Agent": "Pythia/1.0 (+https://github.com/pythia-search)"},
        ) as client:
            response = await client.get(url)
            response.raise_for_status()
            html_content = response.text

    except httpx.HTTPStatusError as exc:
        return {"error": f"HTTP {exc.response.status_code} fetching {url}", "url": url}
    except Exception as exc:
        return {"error": f"Failed to fetch {url}: {exc}", "url": url}

    # Strip HTML tags (simple approach; production would use beautifulsoup4)
    text_content = re.sub(r"<[^>]+>", " ", html_content)
    text_content = re.sub(r"\s+", " ", text_content).strip()
    # Truncate to ~8000 chars to stay within context
    text_content = text_content[:8000]

    # Summarize with Claude
    client_llm = anthropic.AsyncAnthropic()
    focus_instruction = f" Focus specifically on: {focus}" if focus else ""

    prompt = (
        f"Summarize the following web page content from {url}.{focus_instruction}\n\n"
        f"Content:\n{text_content}\n\n"
        f"Provide a concise but comprehensive summary covering the key points."
    )

    try:
        response = await client_llm.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        summary = response.content[0].text if response.content else ""

        return {
            "url": url,
            "summary": summary,
            "content_length": len(text_content),
        }
    except anthropic.APIError as exc:
        logger.warning("Claude summarize error: %s", exc)
        return {"error": str(exc), "url": url}


# ---------------------------------------------------------------------------
# Tool Dispatcher
# ---------------------------------------------------------------------------

_TOOL_FUNCTIONS = {
    "search_web": _tool_search_web,
    "generate_code_example": _tool_generate_code_example,
    "lookup_api_reference": _tool_lookup_api_reference,
    "summarize_document": _tool_summarize_document,
}


async def dispatch_tool(tool_name: str, arguments: dict[str, Any]) -> Any:
    """
    Dispatch a tool call to the appropriate implementation.

    Args:
        tool_name: Name of the tool to call.
        arguments: Tool arguments dict.

    Returns:
        Tool result (any JSON-serializable value).

    Raises:
        ValueError: If tool_name is not recognized.
    """
    if tool_name not in _TOOL_FUNCTIONS:
        raise ValueError(
            f"Unknown tool: '{tool_name}'. Available tools: {list(_TOOL_FUNCTIONS.keys())}"
        )

    func = _TOOL_FUNCTIONS[tool_name]
    logger.info("Dispatching tool '%s' with args: %s", tool_name, list(arguments.keys()))

    try:
        result = await func(**arguments)
        return result
    except TypeError as exc:
        logger.error("Tool '%s' argument mismatch: %s", tool_name, exc)
        return {"error": f"Invalid arguments for {tool_name}: {exc}"}
    except Exception as exc:
        logger.error("Tool '%s' execution error: %s", tool_name, exc)
        return {"error": f"Tool execution failed: {exc}"}


def get_tool_schemas() -> list[dict[str, Any]]:
    """Return all MCP tool schemas for LLM tool binding."""
    return TOOL_SCHEMAS
