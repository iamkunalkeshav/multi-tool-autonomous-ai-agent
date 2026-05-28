"""
LangGraph workflow assembly — the main graph connecting all nodes and edges.

This module compiles the complete StateGraph from individual nodes and
conditional routing functions, producing the runnable agent workflow.
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from app.graph.edges import (
    route_after_decision,
    route_after_planning,
    route_after_preprocessing,
    route_after_tool_router,
    route_after_validation,
)
from app.graph.nodes import (
    calculator_tool,
    end_or_continue_decision,
    input_preprocessor,
    memory_summarizer,
    planner,
    response_generator,
    structured_data_tool,
    tool_result_validator,
    tool_router,
    web_search_tool,
)
from app.models.state import AgentState


def build_agent_graph() -> StateGraph:
    """
    Build and compile the multi-tool autonomous agent graph.

    Graph structure:
    ┌─────────────────────┐
    │ input_preprocessor  │
    └──────────┬──────────┘
               │
    ┌──────────▼──────────┐
    │      planner        │◄──────────────────────┐
    └──────────┬──────────┘                       │
               │                                   │
    ┌──────────▼──────────┐                       │
    │    tool_router      │◄───────────┐          │
    └──────────┬──────────┘            │          │
               │                        │          │
        ┌──────┼──────┐                │          │
        ▼      ▼      ▼                │          │
    [search] [calc] [data]             │          │
        └──────┼──────┘                │          │
               │                        │          │
    ┌──────────▼──────────┐            │          │
    │  tool_result_valid  │────────────┘──────────┘
    └──────────┬──────────┘  (retry)
               │ (valid)
    ┌──────────▼──────────┐
    │ memory_summarizer   │
    └──────────┬──────────┘
               │
    ┌──────────▼──────────┐
    │ end_or_continue     │
    └──────────┬──────────┘
               │
        ┌──────┴──────┐
        ▼             ▼
    [continue→      [end→
     tool_router]    response_generator]
                      │
                      ▼
                    [END]
    """
    graph = StateGraph(AgentState)

    # --- Add Nodes ---
    graph.add_node("input_preprocessor", input_preprocessor)
    graph.add_node("planner", planner)
    graph.add_node("tool_router", tool_router)
    graph.add_node("web_search_tool", web_search_tool)
    graph.add_node("calculator_tool", calculator_tool)
    graph.add_node("structured_data_tool", structured_data_tool)
    graph.add_node("tool_result_validator", tool_result_validator)
    graph.add_node("memory_summarizer", memory_summarizer)
    graph.add_node("response_generator", response_generator)
    graph.add_node("end_or_continue_decision", end_or_continue_decision)

    # --- Set Entry Point ---
    graph.set_entry_point("input_preprocessor")

    # --- Add Conditional Edges ---

    # After preprocessing: planner or end
    graph.add_conditional_edges(
        "input_preprocessor",
        route_after_preprocessing,
        {"planner": "planner", "__end__": END},
    )

    # After planning: tool_router or response_generator
    graph.add_conditional_edges(
        "planner",
        route_after_planning,
        {
            "tool_router": "tool_router",
            "response_generator": "response_generator",
        },
    )

    # After tool routing: dispatch to specific tool or response
    graph.add_conditional_edges(
        "tool_router",
        route_after_tool_router,
        {
            "web_search_tool": "web_search_tool",
            "calculator_tool": "calculator_tool",
            "structured_data_tool": "structured_data_tool",
            "response_generator": "response_generator",
        },
    )

    # After each tool: go to validator
    graph.add_edge("web_search_tool", "tool_result_validator")
    graph.add_edge("calculator_tool", "tool_result_validator")
    graph.add_edge("structured_data_tool", "tool_result_validator")

    # After validation: memory_summarizer, planner retry, or tool_router retry
    graph.add_conditional_edges(
        "tool_result_validator",
        route_after_validation,
        {
            "memory_summarizer": "memory_summarizer",
            "planner": "planner",
            "tool_router": "tool_router",
        },
    )

    # After memory summarization: decide to continue or end
    graph.add_edge("memory_summarizer", "end_or_continue_decision")

    # After decision: continue loop or generate final response
    graph.add_conditional_edges(
        "end_or_continue_decision",
        route_after_decision,
        {
            "tool_router": "tool_router",
            "response_generator": "response_generator",
        },
    )

    # Response generator is terminal
    graph.add_edge("response_generator", END)

    return graph.compile()


# Pre-compiled graph instance
agent_graph = None


def get_agent_graph():
    """Get or create the compiled agent graph (singleton)."""
    global agent_graph
    if agent_graph is None:
        agent_graph = build_agent_graph()
    return agent_graph
