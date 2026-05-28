"""
Unit tests for all three agent tools.

Tests cover:
- Calculator: arithmetic, functions, statistics, edge cases, safety
- Web search: query execution, mock provider, empty queries
- Structured data: list sources, query, search, aggregate, errors
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.tools.calculator import CalculatorTool, safe_calculate
from app.tools.structured_data import StructuredDataTool
from app.tools.web_search import MockSearchProvider, WebSearchTool


# ==========================================================================
# Calculator Tool Tests
# ==========================================================================

class TestCalculatorTool:
    """Tests for the Calculator tool."""

    def setup_method(self):
        self.tool = CalculatorTool()

    def test_basic_arithmetic(self):
        """Test simple math operations."""
        result = self.tool.run({"expression": "2 + 3"})
        assert result.is_success()
        assert result.outputs == "5"

    def test_multiplication(self):
        result = self.tool.run({"expression": "7 * 8"})
        assert result.is_success()
        assert result.outputs == "56"

    def test_division(self):
        result = self.tool.run({"expression": "100 / 4"})
        assert result.is_success()
        assert result.outputs == "25.0"

    def test_power(self):
        result = self.tool.run({"expression": "2 ** 10"})
        assert result.is_success()
        assert result.outputs == "1024"

    def test_complex_expression(self):
        result = self.tool.run({"expression": "(10 + 5) * 3 - 7"})
        assert result.is_success()
        assert result.outputs == "38"

    def test_sqrt_function(self):
        result = self.tool.run({"expression": "sqrt(144)"})
        assert result.is_success()
        assert result.outputs == "12.0"

    def test_mean_statistics(self):
        result = self.tool.run({"expression": "mean([10, 20, 30, 40, 50])"})
        assert result.is_success()
        assert result.outputs == "30"

    def test_median_statistics(self):
        result = self.tool.run({"expression": "median([1, 3, 5, 7, 9])"})
        assert result.is_success()
        assert result.outputs == "5"

    def test_empty_expression(self):
        result = self.tool.run({"expression": ""})
        assert not result.is_success()
        assert result.status == "error"

    def test_invalid_expression(self):
        result = self.tool.run({"expression": "import os"})
        assert not result.is_success()
        assert result.status == "error"

    def test_division_by_zero(self):
        result = self.tool.run({"expression": "1 / 0"})
        assert not result.is_success()

    def test_pi_constant(self):
        result = self.tool.run({"expression": "pi"})
        assert result.is_success()
        assert "3.14" in result.outputs

    def test_safe_calculate_direct(self):
        assert safe_calculate("2 + 3") == 5
        assert safe_calculate("sqrt(16)") == 4.0

    def test_definition(self):
        defn = self.tool.definition
        assert defn.name == "calculator"
        assert "expression" in json.dumps(defn.parameters_schema)


# ==========================================================================
# Web Search Tool Tests
# ==========================================================================

class TestWebSearchTool:
    """Tests for the Web Search tool with mock provider."""

    def setup_method(self):
        self.tool = WebSearchTool(provider=MockSearchProvider())

    def test_default_search(self):
        result = self.tool.run({"query": "test query"})
        assert result.is_success()
        assert result.outputs  # Should have some output

    def test_python_search(self):
        result = self.tool.run({"query": "python programming"})
        assert result.is_success()
        assert "Python" in result.outputs

    def test_weather_search(self):
        result = self.tool.run({"query": "current weather"})
        assert result.is_success()
        assert "weather" in result.outputs.lower() or "Weather" in result.outputs

    def test_empty_query(self):
        result = self.tool.run({"query": ""})
        assert not result.is_success()
        assert "Empty" in result.error

    def test_max_results(self):
        result = self.tool.run({"query": "test", "max_results": 1})
        assert result.is_success()
        assert result.metadata.get("result_count", 0) >= 1

    def test_mock_confidence(self):
        result = self.tool.run({"query": "test"})
        assert result.confidence == 0.6  # Mock provider confidence

    def test_definition(self):
        defn = self.tool.definition
        assert defn.name == "web_search"
        assert len(defn.examples) > 0

    def test_result_format(self):
        result = self.tool.run({"query": "AI agents"})
        assert result.is_success()
        assert "**" in result.outputs  # Should have markdown bold titles
        assert "URL:" in result.outputs


# ==========================================================================
# Structured Data Tool Tests
# ==========================================================================

class TestStructuredDataTool:
    """Tests for the Structured Data tool."""

    def setup_method(self):
        # Use the project's data directory
        data_dir = Path(__file__).parent.parent / "data"
        self.tool = StructuredDataTool(data_dir=data_dir)

    def test_list_sources(self):
        result = self.tool.run({"action": "list_sources"})
        assert result.is_success()
        assert "company_metrics" in result.outputs
        assert "product_catalog" in result.outputs

    def test_query_json(self):
        result = self.tool.run({
            "action": "query",
            "source": "company_metrics.json",
        })
        assert result.is_success()
        assert "Engineering" in result.outputs

    def test_query_csv(self):
        result = self.tool.run({
            "action": "query",
            "source": "product_catalog.csv",
        })
        assert result.is_success()
        assert "CloudAI" in result.outputs

    def test_filter_query(self):
        result = self.tool.run({
            "action": "query",
            "source": "company_metrics.json",
            "filters": {"department": "Engineering"},
        })
        assert result.is_success()
        assert "Engineering" in result.outputs

    def test_search(self):
        result = self.tool.run({
            "action": "search",
            "source": "product_catalog.csv",
            "search_term": "Machine Learning",
        })
        assert result.is_success()
        assert "Machine Learning" in result.outputs

    def test_aggregate_count(self):
        result = self.tool.run({
            "action": "aggregate",
            "source": "company_metrics.json",
            "aggregation": {"function": "count"},
        })
        assert result.is_success()
        assert "8" in result.outputs  # 8 departments

    def test_aggregate_sum(self):
        result = self.tool.run({
            "action": "aggregate",
            "source": "company_metrics.json",
            "aggregation": {"function": "sum", "field": "team_size"},
        })
        assert result.is_success()

    def test_aggregate_average(self):
        result = self.tool.run({
            "action": "aggregate",
            "source": "company_metrics.json",
            "aggregation": {"function": "average", "field": "satisfaction_score"},
        })
        assert result.is_success()

    def test_missing_source(self):
        result = self.tool.run({
            "action": "query",
            "source": "nonexistent.json",
        })
        assert not result.is_success()
        assert "not found" in result.error.lower()

    def test_missing_action_source(self):
        result = self.tool.run({"action": "query"})
        assert not result.is_success()

    def test_definition(self):
        defn = self.tool.definition
        assert defn.name == "structured_data"
        assert "JSON" in defn.description or "json" in defn.description.lower()


# ==========================================================================
# Tool Registry Tests
# ==========================================================================

class TestToolRegistry:
    """Tests for the tool registry."""

    def test_create_default_registry(self):
        from app.tools.base import create_default_registry

        registry = create_default_registry()
        assert "web_search" in registry.list_names()
        assert "calculator" in registry.list_names()
        assert "structured_data" in registry.list_names()

    def test_execute_known_tool(self):
        from app.tools.base import create_default_registry

        registry = create_default_registry()
        result = registry.execute("calculator", {"expression": "1 + 1"})
        assert result.is_success()
        assert result.outputs == "2"

    def test_execute_unknown_tool(self):
        from app.tools.base import create_default_registry

        registry = create_default_registry()
        result = registry.execute("nonexistent_tool", {})
        assert not result.is_success()
        assert "Unknown tool" in result.error
