"""Small, validated tools available to the agent."""

from __future__ import annotations

import logging
from course_agent.knowledge.database import get_paid_sales
from course_agent.knowledge.embeddings import search_vectors

LOGGER = logging.getLogger("agent")


def search_docs(query: str) -> str:
    """Return semantically related passages from the SQLite vector index."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    results = search_vectors(query)
    if not results:
        return "No matching passages found in local documents."
    return "\n\n".join(f"Source: {name}\nSimilarity: {score:.4f}\nPassage: {text[:900]}" for name, text, score in results)


TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search imported local documents by semantic similarity for evidence. Use this when the user asks about the provided materials.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Short search query"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }
]


TOOL_SPECS.append({
    "type": "function",
    "function": {
        "name": "get_paid_sales",
        "description": "Get the count and total yuan amount of paid orders for a month from the demo database.",
        "parameters": {
            "type": "object",
            "properties": {"month": {"type": "string", "description": "Month in YYYY-MM format"}},
            "required": ["month"],
            "additionalProperties": False,
        },
    },
})


def run_tool(name: str, arguments: dict) -> str:
    if name == "get_paid_sales":
        if not isinstance(arguments, dict) or set(arguments) != {"month"}:
            raise ValueError("get_paid_sales expects exactly one argument: month")
        result = get_paid_sales(arguments["month"])
        LOGGER.info("tool=%s month=%r", name, arguments["month"])
        return result
    if name != "search_docs":
        raise ValueError(f"Unknown tool: {name}")
    if not isinstance(arguments, dict) or set(arguments) != {"query"}:
        raise ValueError("search_docs expects exactly one argument: query")
    result = search_docs(arguments["query"])
    LOGGER.info("tool=%s query=%r result_chars=%d", name, arguments["query"], len(result))
    return result
