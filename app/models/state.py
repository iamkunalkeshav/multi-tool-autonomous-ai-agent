

"""Typed agent state model for LangGraph workflow."""

from typing import Any, Dict, List, Optional

# Annotated, AnyMessage, and add_messages must be in this module's namespace
# for Python 3.9 compatibility. LangGraph's MessagesState defines:
#   messages: Annotated[list[AnyMessage], add_messages]
# Python 3.9's get_type_hints() evaluates these forward references in the
# subclass module's globals, so all referenced names must be importable here.
try:
    from typing import Annotated
except ImportError:
    from typing_extensions import Annotated  # noqa: F401

from langgraph.graph.message import AnyMessage, add_messages  # noqa: F401

from pydantic import BaseModel, Field
from langgraph.graph import MessagesState


class PlanStep(BaseModel):
    """A single step in the agent's execution plan."""

    step_number: int = Field(description="Sequential step number")
    description: str = Field(description="What this step should accomplish")
    tool_needed: Optional[str] = Field(default=None, description="Tool required, if any")
    status: str = Field(default="pending", description="pending | in_progress | completed | failed")
    result: Optional[str] = Field(default=None, description="Result of executing this step")


class TokenUsage(BaseModel):
    """Tracks token consumption across the agent's lifecycle."""

    prompt_tokens: int = Field(default=0, description="Total prompt tokens consumed")
    completion_tokens: int = Field(default=0, description="Total completion tokens consumed")
    total_tokens: int = Field(default=0, description="Grand total tokens")
    estimated_cost_usd: float = Field(default=0.0, description="Estimated cost in USD")


class StepRecord(BaseModel):
    """Record of a single executed step for history tracking."""

    step_number: int
    node_name: str
    action: str
    tool_used: Optional[str] = None
    tool_input: Optional[str] = None
    tool_output: Optional[str] = None
    validation_status: Optional[str] = None
    reasoning: Optional[str] = None
    timestamp: Optional[str] = None


class AgentState(MessagesState):
    """
    Typed state model for the LangGraph multi-tool agent workflow.

    This extends MessagesState (a TypedDict) to include message history
    management while adding all custom fields needed for multi-step
    planning, tool routing, validation, and memory summarization.

    Note: This is a TypedDict, not a Pydantic model. Access fields
    with dict-style syntax: state["user_goal"], not state.user_goal.
    """

    # --- Goal & Planning ---
    user_goal: str
    current_plan: List[dict]
    current_step: int

    # --- Step History ---
    step_history: List[dict]

    # --- Tool Routing ---
    selected_tool: Optional[str]
    tool_input: Optional[str]
    tool_output: Optional[str]
    validation_status: Optional[str]

    # --- Memory ---
    memory_summary: str
    memory_stats: Dict[str, Any]

    # --- Output ---
    final_answer: Optional[str]

    # --- Control Flow ---
    iteration_count: int
    max_iterations: int
    should_continue: bool
    needs_retry: bool
    retry_reason: Optional[str]

    # --- Metrics ---
    token_usage: Dict[str, Any]

    # --- Error Handling ---
    error: Optional[str]
    error_count: int
    max_errors: int
