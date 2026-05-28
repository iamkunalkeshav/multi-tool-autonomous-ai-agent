"""
Baseline ReAct-style agent for comparison benchmarking.

Implements a simple ReAct (Reasoning + Acting) loop using LangChain's
agent framework as a baseline to compare against the LangGraph
multi-tool agent.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from rich.console import Console

from app.config import get_llm
from app.tools.base import create_default_registry

console = Console()


class BaselineReActAgent:
    """
    Simple ReAct-style agent implementing a Thought → Action → Observation loop.

    This serves as a baseline for comparison against the more sophisticated
    LangGraph multi-tool agent. It uses a simpler architecture without
    separate planning, validation, or memory management nodes.
    """

    def __init__(self, max_iterations: int = 10) -> None:
        self.llm = get_llm()
        self.registry = create_default_registry()
        self.max_iterations = max_iterations
        self.tool_calls: list[dict[str, Any]] = []
        self.invalid_tool_calls: int = 0
        self.total_tokens: int = 0

    def run(self, goal: str) -> dict[str, Any]:
        """
        Execute the ReAct loop for a given goal.

        Returns a results dict with the final answer, metrics, and trace.
        """
        start_time = time.time()
        tool_descriptions = "\n".join(
            f"- {t.name}: {t.description}" for t in self.registry.list_tools()
        )

        messages = [
            HumanMessage(content=f"""You are a ReAct agent. For each step, output your response in this exact JSON format:
{{
    "thought": "your reasoning about what to do",
    "action": "tool_name or 'finish'",
    "action_input": {{}} or "final answer string"
}}

Available tools:
{tool_descriptions}

When you have enough information to answer, use action='finish' and put your final answer in action_input.

Goal: {goal}""")
        ]

        trace: list[dict[str, Any]] = []
        final_answer = ""
        iterations = 0

        for i in range(self.max_iterations):
            iterations = i + 1
            console.log(f"[dim]ReAct iteration {iterations}[/dim]")

            try:
                response = self.llm.invoke(messages)
                response_text = response.content.strip()

                # Parse the ReAct response
                if "```" in response_text:
                    response_text = response_text.split("```")[1]
                    if response_text.startswith("json"):
                        response_text = response_text[4:]
                    response_text = response_text.strip()

                try:
                    parsed = json.loads(response_text)
                except json.JSONDecodeError:
                    # Try to extract JSON from the response
                    import re
                    json_match = re.search(r'\{[^{}]*\}', response_text, re.DOTALL)
                    if json_match:
                        parsed = json.loads(json_match.group())
                    else:
                        parsed = {"thought": response_text, "action": "finish", "action_input": response_text}

                thought = parsed.get("thought", "")
                action = parsed.get("action", "finish")
                action_input = parsed.get("action_input", "")

                trace.append({
                    "iteration": iterations,
                    "thought": thought,
                    "action": action,
                    "action_input": action_input,
                })

                # Check if agent is finished
                if action == "finish":
                    final_answer = str(action_input)
                    break

                # Execute tool
                if action in self.registry.list_names():
                    if isinstance(action_input, str):
                        try:
                            tool_inputs = json.loads(action_input)
                        except json.JSONDecodeError:
                            tool_inputs = {"query": action_input, "expression": action_input}
                    else:
                        tool_inputs = action_input

                    result = self.registry.execute(action, tool_inputs)
                    observation = result.to_message_content()

                    self.tool_calls.append({
                        "tool": action,
                        "inputs": tool_inputs,
                        "status": result.status,
                    })

                    trace[-1]["observation"] = observation

                    messages.append(HumanMessage(
                        content=f"Observation: {observation}\n\nContinue with your next thought/action in JSON format."
                    ))
                else:
                    self.invalid_tool_calls += 1
                    observation = f"Error: Tool '{action}' not found. Available: {self.registry.list_names()}"
                    trace[-1]["observation"] = observation
                    messages.append(HumanMessage(
                        content=f"Observation: {observation}\n\nContinue with your next thought/action in JSON format."
                    ))

            except Exception as e:
                console.log(f"[red]ReAct error: {e}[/red]")
                trace.append({"iteration": iterations, "error": str(e)})
                break

        elapsed = time.time() - start_time

        if not final_answer and trace:
            # Use last thought as answer if agent didn't explicitly finish
            last = trace[-1]
            final_answer = last.get("thought", last.get("observation", "No answer generated"))

        return {
            "goal": goal,
            "final_answer": final_answer,
            "iterations": iterations,
            "tool_calls": self.tool_calls,
            "invalid_tool_calls": self.invalid_tool_calls,
            "trace": trace,
            "latency_seconds": round(elapsed, 3),
            "total_tokens": self.total_tokens,
        }
