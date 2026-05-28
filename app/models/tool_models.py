"""Structured tool response models ensuring consistent tool output format."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class ToolResponse(BaseModel):
    """
    Standardized response model returned by every tool.

    All tools MUST return this structure to ensure the validator
    and downstream nodes can process results consistently.
    """

    status: str = Field(
        description="Execution status: 'success' | 'error' | 'partial'"
    )
    tool_name: str = Field(description="Name of the tool that produced this response")
    inputs: dict[str, Any] = Field(
        default_factory=dict, description="The inputs that were passed to the tool"
    )
    outputs: Any = Field(
        default=None, description="Primary output data from the tool"
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0 and 1",
    )
    error: Optional[str] = Field(
        default=None, description="Error message if status is 'error'"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata (timing, source, etc.)"
    )

    def is_success(self) -> bool:
        """Check if the tool execution was successful."""
        return self.status == "success"

    def to_message_content(self) -> str:
        """Format tool response as a readable string for the agent's message history."""
        if self.is_success():
            return (
                f"[{self.tool_name}] Result (confidence: {self.confidence:.0%}):\n"
                f"{self.outputs}"
            )
        return f"[{self.tool_name}] Error: {self.error}"


class ToolDefinition(BaseModel):
    """Metadata describing an available tool for the router."""

    name: str = Field(description="Unique tool identifier")
    description: str = Field(description="What this tool does — used by the LLM to select tools")
    parameters_schema: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON Schema describing expected input parameters",
    )
    examples: list[str] = Field(
        default_factory=list,
        description="Example queries this tool can handle",
    )
