"""Base tool interface and tool registry."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

from rich.console import Console

from app.models.tool_models import ToolDefinition, ToolResponse

console = Console()


class BaseTool(ABC):
    """
    Abstract base class for all agent tools.

    Every tool must implement `_execute` and provide a `definition`
    property describing its capabilities for the router.
    """

    @property
    @abstractmethod
    def definition(self) -> ToolDefinition:
        """Return metadata about this tool for the router."""
        ...

    @abstractmethod
    def _execute(self, inputs: dict[str, Any]) -> ToolResponse:
        """Internal execution logic — override in subclasses."""
        ...

    def run(self, inputs: dict[str, Any]) -> ToolResponse:
        """
        Execute the tool with timing, error handling, and logging.

        This is the public entry point — wraps `_execute` with
        standardized error handling and metadata injection.
        """
        start_time = time.time()
        try:
            response = self._execute(inputs)
            elapsed = time.time() - start_time
            response.metadata["execution_time_ms"] = round(elapsed * 1000, 2)
            console.log(
                f"[green]✓[/green] {self.definition.name} completed in {elapsed:.3f}s"
            )
            return response
        except Exception as e:
            elapsed = time.time() - start_time
            console.log(f"[red]✗[/red] {self.definition.name} failed: {e}")
            return ToolResponse(
                status="error",
                tool_name=self.definition.name,
                inputs=inputs,
                outputs=None,
                confidence=0.0,
                error=str(e),
                metadata={"execution_time_ms": round(elapsed * 1000, 2)},
            )


class ToolRegistry:
    """
    Central registry for all available tools.

    The tool_router node uses this to discover available tools
    and dispatch execution to the correct one.
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Register a tool by its definition name."""
        name = tool.definition.name
        self._tools[name] = tool
        console.log(f"[blue]⊕[/blue] Registered tool: {name}")

    def get(self, name: str) -> BaseTool | None:
        """Retrieve a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[ToolDefinition]:
        """Return definitions of all registered tools."""
        return [t.definition for t in self._tools.values()]

    def list_names(self) -> list[str]:
        """Return names of all registered tools."""
        return list(self._tools.keys())

    def execute(self, tool_name: str, inputs: dict[str, Any]) -> ToolResponse:
        """Look up and execute a tool by name."""
        tool = self.get(tool_name)
        if tool is None:
            return ToolResponse(
                status="error",
                tool_name=tool_name,
                inputs=inputs,
                confidence=0.0,
                error=f"Unknown tool '{tool_name}'. Available: {self.list_names()}",
            )
        return tool.run(inputs)


def create_default_registry() -> ToolRegistry:
    """Create a ToolRegistry populated with all built-in tools."""
    from app.tools.calculator import CalculatorTool
    from app.tools.structured_data import StructuredDataTool
    from app.tools.web_search import WebSearchTool

    registry = ToolRegistry()
    registry.register(WebSearchTool())
    registry.register(CalculatorTool())
    registry.register(StructuredDataTool())
    return registry
