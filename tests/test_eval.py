"""
Evaluation framework smoke test.

Validates that the benchmark data, scoring logic, and report generation
work correctly without requiring API calls.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from app.evals.benchmark_data import BENCHMARK_TASKS, BenchmarkTask
from app.evals.evaluator import AgentEvaluator


class TestBenchmarkData:
    """Tests for benchmark task definitions."""

    def test_has_ten_tasks(self):
        assert len(BENCHMARK_TASKS) == 10

    def test_all_tasks_have_ids(self):
        ids = [t.task_id for t in BENCHMARK_TASKS]
        assert len(set(ids)) == 10  # All unique

    def test_all_tasks_have_goals(self):
        for task in BENCHMARK_TASKS:
            assert task.goal.strip(), f"Task {task.task_id} has empty goal"

    def test_difficulty_levels(self):
        difficulties = {t.difficulty for t in BENCHMARK_TASKS}
        assert "easy" in difficulties
        assert "medium" in difficulties
        assert "hard" in difficulties

    def test_expected_tools_valid(self):
        valid_tools = {"web_search", "calculator", "structured_data"}
        for task in BENCHMARK_TASKS:
            for tool in task.expected_tools:
                assert tool in valid_tools, f"Task {task.task_id} has invalid tool: {tool}"

    def test_multi_tool_tasks_exist(self):
        multi_tool = [t for t in BENCHMARK_TASKS if len(t.expected_tools) > 1]
        assert len(multi_tool) >= 3, "Should have at least 3 multi-tool tasks"


class TestEvaluatorScoring:
    """Test the evaluator's scoring logic without running agents."""

    def setup_method(self):
        self.evaluator = AgentEvaluator()

    def test_perfect_score(self):
        task = BenchmarkTask(
            task_id="T_TEST",
            goal="Test goal",
            expected_tools=["calculator"],
            expected_keywords=["result", "answer"],
        )
        result = {
            "tools_used": ["calculator"],
            "final_answer": "The result and answer is 42",
        }
        score = self.evaluator._score_response(task, result)
        assert score["tool_accuracy"] == 1.0
        assert score["keyword_score"] == 1.0
        assert score["quality_score"] == 1.0

    def test_zero_keyword_score(self):
        task = BenchmarkTask(
            task_id="T_TEST",
            goal="Test goal",
            expected_tools=["calculator"],
            expected_keywords=["specific_word"],
        )
        result = {
            "tools_used": ["calculator"],
            "final_answer": "Some completely unrelated response",
        }
        score = self.evaluator._score_response(task, result)
        assert score["keyword_score"] == 0.0

    def test_partial_tool_accuracy(self):
        task = BenchmarkTask(
            task_id="T_TEST",
            goal="Test",
            expected_tools=["web_search", "calculator"],
            expected_keywords=[],
        )
        result = {
            "tools_used": ["calculator"],
            "final_answer": "answer",
        }
        score = self.evaluator._score_response(task, result)
        assert score["tool_accuracy"] == 0.5

    def test_extra_tools(self):
        task = BenchmarkTask(
            task_id="T_TEST",
            goal="Test",
            expected_tools=["calculator"],
            expected_keywords=[],
        )
        result = {
            "tools_used": ["calculator", "web_search"],
            "final_answer": "answer",
        }
        score = self.evaluator._score_response(task, result)
        assert score["tool_accuracy"] == 1.0  # Expected tool was used
        assert "web_search" in score["extra_tools"]

    def test_no_answer(self):
        task = BenchmarkTask(
            task_id="T_TEST",
            goal="Test",
            expected_tools=[],
            expected_keywords=["keyword"],
        )
        result = {
            "tools_used": [],
            "final_answer": "",
        }
        score = self.evaluator._score_response(task, result)
        assert score["keyword_score"] == 0.0
