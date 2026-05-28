"""
Benchmark dataset — 10 realistic user tasks for evaluation.

Each task defines:
- A natural language goal
- Expected tool(s) to be used
- Expected key facts in the response
- Difficulty level
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class BenchmarkTask(BaseModel):
    """A single benchmark evaluation task."""

    task_id: str
    goal: str
    expected_tools: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(
        default_factory=list,
        description="Keywords that should appear in a good response",
    )
    difficulty: str = Field(default="medium", description="easy | medium | hard")
    category: str = Field(default="general")


BENCHMARK_TASKS: list[BenchmarkTask] = [
    BenchmarkTask(
        task_id="T01",
        goal="What is the total quarterly revenue across all departments in our company?",
        expected_tools=["structured_data"],
        expected_keywords=["revenue", "total", "departments"],
        difficulty="easy",
        category="data_retrieval",
    ),
    BenchmarkTask(
        task_id="T02",
        goal="Calculate the compound interest on $10,000 invested at 5% annual rate for 3 years, compounded monthly.",
        expected_tools=["calculator"],
        expected_keywords=["compound", "interest", "10000"],
        difficulty="medium",
        category="calculation",
    ),
    BenchmarkTask(
        task_id="T03",
        goal="Search for the latest developments in large language model research and summarize the key trends.",
        expected_tools=["web_search"],
        expected_keywords=["language model", "research", "trends"],
        difficulty="medium",
        category="research",
    ),
    BenchmarkTask(
        task_id="T04",
        goal="Which department has the highest satisfaction score, and what are their key projects?",
        expected_tools=["structured_data"],
        expected_keywords=["satisfaction", "score", "projects"],
        difficulty="easy",
        category="data_retrieval",
    ),
    BenchmarkTask(
        task_id="T05",
        goal="Find all Machine Learning products in our catalog, calculate their average price, and search for competitor pricing.",
        expected_tools=["structured_data", "calculator", "web_search"],
        expected_keywords=["machine learning", "price", "average"],
        difficulty="hard",
        category="multi_tool",
    ),
    BenchmarkTask(
        task_id="T06",
        goal="What is the standard deviation of team sizes across all departments?",
        expected_tools=["structured_data", "calculator"],
        expected_keywords=["standard deviation", "team"],
        difficulty="medium",
        category="analysis",
    ),
    BenchmarkTask(
        task_id="T07",
        goal="Search for best practices in AI agent evaluation and explain how our system compares.",
        expected_tools=["web_search"],
        expected_keywords=["evaluation", "best practices", "agent"],
        difficulty="medium",
        category="research",
    ),
    BenchmarkTask(
        task_id="T08",
        goal="List all active products with a rating above 4.5 and calculate the total potential revenue if each sells 100 units.",
        expected_tools=["structured_data", "calculator"],
        expected_keywords=["active", "rating", "revenue", "units"],
        difficulty="hard",
        category="multi_tool",
    ),
    BenchmarkTask(
        task_id="T09",
        goal="What is 2^32 and what is the significance of this number in computing?",
        expected_tools=["calculator", "web_search"],
        expected_keywords=["4294967296", "computing", "32-bit"],
        difficulty="medium",
        category="multi_tool",
    ),
    BenchmarkTask(
        task_id="T10",
        goal="Analyze our company's growth: which department has the highest annual growth percentage, "
        "and how does this compare to industry benchmarks?",
        expected_tools=["structured_data", "web_search"],
        expected_keywords=["growth", "percentage", "industry", "benchmark"],
        difficulty="hard",
        category="analysis",
    ),
]
