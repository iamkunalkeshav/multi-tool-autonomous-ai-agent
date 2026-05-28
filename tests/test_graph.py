"""
Graph workflow integration test.

Tests the LangGraph workflow structure and basic flow
without requiring an OpenAI API key.
"""

from __future__ import annotations

import pytest

from app.models.state import AgentState, PlanStep, StepRecord, TokenUsage
from app.graph.edges import (
    route_after_decision,
    route_after_planning,
    route_after_preprocessing,
    route_after_tool_router,
    route_after_validation,
)


class TestAgentState:
    """Test the AgentState model."""

    def test_default_state(self):
        """Test that AgentState can be created as a TypedDict."""
        state: AgentState = {
            "messages": [],
            "user_goal": "",
            "iteration_count": 0,
            "max_iterations": 15,
            "should_continue": True,
            "error": None,
            "current_plan": [],
            "current_step": 0,
            "step_history": [],
            "selected_tool": None,
            "tool_input": None,
            "tool_output": None,
            "validation_status": None,
            "memory_summary": "",
            "memory_stats": {},
            "final_answer": None,
            "needs_retry": False,
            "retry_reason": None,
            "token_usage": {},
            "error_count": 0,
            "max_errors": 3,
        }
        assert state["user_goal"] == ""
        assert state["iteration_count"] == 0
        assert state["max_iterations"] == 15
        assert state["should_continue"] is True
        assert state["error"] is None

    def test_plan_step(self):
        step = PlanStep(
            step_number=1,
            description="Search for AI trends",
            tool_needed="web_search",
        )
        assert step.status == "pending"
        assert step.tool_needed == "web_search"

    def test_step_record(self):
        record = StepRecord(
            step_number=1,
            node_name="web_search_tool",
            action="Search for data",
            tool_used="web_search",
            validation_status="valid",
        )
        assert record.tool_used == "web_search"

    def test_token_usage(self):
        usage = TokenUsage()
        assert usage.total_tokens == 0
        assert usage.estimated_cost_usd == 0.0


class TestEdgeRouting:
    """Test conditional edge routing functions."""

    def test_route_preprocessing_success(self):
        state = {"error": None, "messages": []}
        result = route_after_preprocessing(state)
        assert result == "planner"

    def test_route_preprocessing_error(self):
        state = {"error": "No goal provided", "messages": []}
        result = route_after_preprocessing(state)
        assert result == "__end__"

    def test_route_planning_with_tools(self):
        state = {
            "current_plan": [
                PlanStep(step_number=1, description="Search web", tool_needed="web_search")
            ],
            "messages": [],
        }
        result = route_after_planning(state)
        assert result == "tool_router"

    def test_route_planning_no_tools(self):
        state = {
            "current_plan": [
                PlanStep(step_number=1, description="Answer directly", tool_needed=None)
            ],
            "messages": [],
        }
        result = route_after_planning(state)
        assert result == "response_generator"

    def test_route_tool_router_web_search(self):
        state = {"selected_tool": "web_search", "messages": []}
        result = route_after_tool_router(state)
        assert result == "web_search_tool"

    def test_route_tool_router_calculator(self):
        state = {"selected_tool": "calculator", "messages": []}
        result = route_after_tool_router(state)
        assert result == "calculator_tool"

    def test_route_tool_router_structured_data(self):
        state = {"selected_tool": "structured_data", "messages": []}
        result = route_after_tool_router(state)
        assert result == "structured_data_tool"

    def test_route_tool_router_none(self):
        state = {"selected_tool": None, "messages": []}
        result = route_after_tool_router(state)
        assert result == "response_generator"

    def test_route_validation_valid(self):
        state = {
            "validation_status": "valid",
            "needs_retry": False,
            "messages": [],
        }
        result = route_after_validation(state)
        assert result == "memory_summarizer"

    def test_route_validation_invalid_retry(self):
        state = {
            "validation_status": "invalid",
            "needs_retry": True,
            "retry_reason": "Tool error",
            "messages": [],
        }
        result = route_after_validation(state)
        assert result == "tool_router"

    def test_route_validation_invalid_replan(self):
        state = {
            "validation_status": "invalid",
            "needs_retry": True,
            "retry_reason": "Output not relevant to the step",
            "messages": [],
        }
        result = route_after_validation(state)
        assert result == "planner"

    def test_route_decision_continue(self):
        state = {"should_continue": True, "messages": []}
        result = route_after_decision(state)
        assert result == "tool_router"

    def test_route_decision_end(self):
        state = {"should_continue": False, "messages": []}
        result = route_after_decision(state)
        assert result == "response_generator"


class TestGraphStructure:
    """Test that the graph compiles and has the expected structure."""

    def test_graph_compiles(self):
        """Verify that the graph can be compiled without errors."""
        from app.graph.workflow import build_agent_graph

        graph = build_agent_graph()
        assert graph is not None

    def test_graph_has_all_nodes(self):
        """Verify the graph has all 10 expected nodes."""
        from app.graph.workflow import build_agent_graph

        graph = build_agent_graph()
        # The compiled graph should have the node names
        node_names = set(graph.get_graph().nodes.keys())
        expected_nodes = {
            "input_preprocessor",
            "planner",
            "tool_router",
            "web_search_tool",
            "calculator_tool",
            "structured_data_tool",
            "tool_result_validator",
            "memory_summarizer",
            "response_generator",
            "end_or_continue_decision",
            "__start__",
            "__end__",
        }
        assert expected_nodes.issubset(node_names), f"Missing nodes: {expected_nodes - node_names}"
