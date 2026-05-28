"""
Web search tool with pluggable provider interface.

Provider priority:
1. Tavily (if TAVILY_API_KEY is set)
2. SerpAPI (if SERPAPI_API_KEY is set)
3. Mock fallback (always available)
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any

from rich.console import Console

from app.models.tool_models import ToolDefinition, ToolResponse
from app.tools.base import BaseTool

console = Console()


# ---------------------------------------------------------------------------
# Provider interface
# ---------------------------------------------------------------------------

class SearchProvider(ABC):
    """Abstract interface for web search providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        ...

    @abstractmethod
    def search(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        """Return a list of result dicts with keys: title, url, snippet."""
        ...


class TavilyProvider(SearchProvider):
    """Tavily search API provider."""

    @property
    def provider_name(self) -> str:
        return "tavily"

    def search(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        try:
            from tavily import TavilyClient

            client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
            response = client.search(query=query, max_results=max_results)
            results = []
            for r in response.get("results", []):
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "snippet": r.get("content", ""),
                })
            return results
        except Exception as e:
            console.log(f"[yellow]⚠[/yellow] Tavily search failed: {e}")
            return []


class SerpAPIProvider(SearchProvider):
    """SerpAPI search provider."""

    @property
    def provider_name(self) -> str:
        return "serpapi"

    def search(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        try:
            import requests

            params = {
                "q": query,
                "api_key": os.getenv("SERPAPI_API_KEY"),
                "num": max_results,
                "engine": "google",
            }
            resp = requests.get("https://serpapi.com/search", params=params, timeout=10)
            data = resp.json()
            results = []
            for r in data.get("organic_results", [])[:max_results]:
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("link", ""),
                    "snippet": r.get("snippet", ""),
                })
            return results
        except Exception as e:
            console.log(f"[yellow]⚠[/yellow] SerpAPI search failed: {e}")
            return []


class MockSearchProvider(SearchProvider):
    """Mock search provider for testing and offline development."""

    MOCK_DATA: dict[str, list[dict[str, Any]]] = {
        "default": [
            {
                "title": "Understanding AI Agents — A Comprehensive Guide",
                "url": "https://example.com/ai-agents-guide",
                "snippet": "AI agents are autonomous systems that perceive their environment, "
                "make decisions, and take actions to achieve specific goals. Modern AI agents "
                "leverage large language models for reasoning and tool use.",
            },
            {
                "title": "LangGraph: Building Stateful AI Workflows",
                "url": "https://example.com/langgraph-guide",
                "snippet": "LangGraph enables building complex, stateful multi-step AI workflows "
                "with conditional routing, cycles, and persistent state management.",
            },
            {
                "title": "Best Practices for Multi-Tool AI Systems",
                "url": "https://example.com/multi-tool-ai",
                "snippet": "When building multi-tool AI systems, key considerations include "
                "tool selection accuracy, error recovery, context preservation, "
                "and evaluation benchmarking.",
            },
        ],
        "python": [
            {
                "title": "Python 3.12 — What's New",
                "url": "https://docs.python.org/3/whatsnew/3.12.html",
                "snippet": "Python 3.12 introduces improved error messages, performance "
                "optimizations, and new typing features for more expressive code.",
            },
            {
                "title": "Python Performance Tips",
                "url": "https://example.com/python-perf",
                "snippet": "Key Python performance optimizations include using built-in functions, "
                "leveraging list comprehensions, and profiling with cProfile.",
            },
        ],
        "weather": [
            {
                "title": "Current Weather Forecast",
                "url": "https://example.com/weather",
                "snippet": "Today's forecast: Partly cloudy with a high of 72°F (22°C). "
                "Winds from the southwest at 10 mph. Humidity at 45%.",
            },
        ],
        "stock market": [
            {
                "title": "Market Update — May 2026",
                "url": "https://example.com/market-update",
                "snippet": "The S&P 500 closed at 5,890 points, up 0.4% for the day. "
                "Tech stocks led the rally with AI-related companies showing strong gains.",
            },
        ],
    }

    @property
    def provider_name(self) -> str:
        return "mock"

    def search(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        query_lower = query.lower()
        # Try to match specific mock categories
        for key, results in self.MOCK_DATA.items():
            if key in query_lower:
                return results[:max_results]
        return self.MOCK_DATA["default"][:max_results]


# ---------------------------------------------------------------------------
# Web Search Tool
# ---------------------------------------------------------------------------

def _select_provider() -> SearchProvider:
    """Select the best available search provider based on API keys."""
    if os.getenv("TAVILY_API_KEY"):
        console.log("[green]🔍[/green] Using Tavily search provider")
        return TavilyProvider()
    if os.getenv("SERPAPI_API_KEY"):
        console.log("[green]🔍[/green] Using SerpAPI search provider")
        return SerpAPIProvider()
    console.log("[yellow]🔍[/yellow] Using mock search provider (no API keys found)")
    return MockSearchProvider()


class WebSearchTool(BaseTool):
    """
    Web search tool with pluggable provider backend.

    Automatically selects the best provider based on available API keys,
    falling back to a rich mock dataset for offline development.
    """

    def __init__(self, provider: SearchProvider | None = None) -> None:
        self._provider = provider or _select_provider()

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="web_search",
            description=(
                "Search the web for current information, facts, news, or data. "
                "Use this when the user's question requires up-to-date or external knowledge "
                "that isn't available in the local knowledge base."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to execute",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum results to return (default: 5)",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
            examples=[
                "What is the current weather in San Francisco?",
                "Latest news about AI regulation",
                "Python 3.12 new features",
                "Stock market performance today",
            ],
        )

    def _execute(self, inputs: dict[str, Any]) -> ToolResponse:
        query = inputs.get("query", "")
        max_results = inputs.get("max_results", 5)

        if not query.strip():
            return ToolResponse(
                status="error",
                tool_name="web_search",
                inputs=inputs,
                confidence=0.0,
                error="Empty search query provided",
            )

        results = self._provider.search(query, max_results=max_results)

        if not results:
            return ToolResponse(
                status="partial",
                tool_name="web_search",
                inputs=inputs,
                outputs="No results found for the query.",
                confidence=0.3,
                metadata={"provider": self._provider.provider_name, "result_count": 0},
            )

        # Format results into readable text
        formatted_parts = []
        for i, r in enumerate(results, 1):
            formatted_parts.append(
                f"{i}. **{r['title']}**\n"
                f"   URL: {r['url']}\n"
                f"   {r['snippet']}"
            )
        formatted_output = "\n\n".join(formatted_parts)

        return ToolResponse(
            status="success",
            tool_name="web_search",
            inputs=inputs,
            outputs=formatted_output,
            confidence=0.85 if self._provider.provider_name != "mock" else 0.6,
            metadata={
                "provider": self._provider.provider_name,
                "result_count": len(results),
                "raw_results": results,
            },
        )
