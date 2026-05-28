"""
Conditional edge routing functions for the LangGraph workflow.

These functions determine the next node to visit based on current state,
implementing the dynamic routing logic described in the architecture.
"""

from __future__ import annotations

from typing import Literal

from rich.console import Console

from app.models.state import AgentState, PlanStep

console = Console()


def route_after_preprocessing(
    state: AgentState,
) -> Literal["planner", "__end__"]:
    """Route after input preprocessing: proceed to planner or end on error."""
    if state.get("error"):
        console.log("  [red]→ Ending (preprocessing error)[/red]")
        return "__end__"
    return "planner"


def route_after_planning(
    state: AgentState,
) -> Literal["tool_router", "response_generator"]:
    """
    Route after planning: go to tool_router if tools needed,
    otherwise straight to response_generator.
    """
    plan = state.get("current_plan", [])

    # Check if any step needs a tool
    has_tool_steps = any(
        (step.tool_needed if isinstance(step, PlanStep) else step.get("tool_needed"))
        for step in plan
    )

    if has_tool_steps:
        console.log("  → Tool Router (plan has tool steps)")
        return "tool_router"
    else:
        console.log("  → Response Generator (no tools needed)")
        return "response_generator"


def route_after_tool_router(
    state: AgentState,
) -> Literal[
    "web_search_tool",
    "calculator_tool",
    "structured_data_tool",
    "response_generator",
]:
    """Route to the selected tool node, or to response if no tool needed."""
    selected = state.get("selected_tool")

    if selected == "web_search":
        console.log("  → Web Search Tool")
        return "web_search_tool"
    elif selected == "calculator":
        console.log("  → Calculator Tool")
        return "calculator_tool"
    elif selected == "structured_data":
        console.log("  → Structured Data Tool")
        return "structured_data_tool"
    else:
        console.log("  → Response Generator (no tool selected)")
        return "response_generator"


def route_after_validation(
    state: AgentState,
) -> Literal["memory_summarizer", "planner", "tool_router"]:
    """
    Route after tool result validation:
    - Valid → memory_summarizer
    - Invalid + retries left → planner (re-plan) or tool_router (retry)
    - Invalid + no retries → memory_summarizer (move on)
    """
    status = state.get("validation_status", "valid")
    needs_retry = state.get("needs_retry", False)

    if status == "valid":
        console.log("  → Memory Summarizer")
        return "memory_summarizer"
    elif needs_retry:
        retry_reason = state.get("retry_reason", "")
        if "not relevant" in retry_reason.lower():
            console.log("  → Planner (re-planning due to irrelevant result)")
            return "planner"
        else:
            console.log("  → Tool Router (retrying tool execution)")
            return "tool_router"
    else:
        console.log("  → Memory Summarizer (no retries left, moving on)")
        return "memory_summarizer"


def route_after_decision(
    state: AgentState,
) -> Literal["tool_router", "response_generator"]:
    """
    Route after end/continue decision:
    - Continue → back to tool_router for next step
    - End → response_generator to produce final answer
    """
    if state.get("should_continue", False):
        console.log("  → Tool Router (continuing)")
        return "tool_router"
    else:
        console.log("  → Response Generator (finishing)")
        return "response_generator"
