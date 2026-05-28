"""
LangGraph node implementations for the multi-tool autonomous agent.

Each node function takes the current AgentState and returns state updates.
Nodes are composed into a graph with conditional edges in workflow.py.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from rich.console import Console

from app.config import get_llm as _create_llm
from app.memory.manager import MemoryManager
from app.models.state import AgentState, PlanStep, StepRecord, TokenUsage
from app.tools.base import ToolRegistry

console = Console()

# Module-level shared resources (initialized lazily)
_llm: BaseChatModel | None = None
_memory_manager: MemoryManager | None = None
_tool_registry: ToolRegistry | None = None


def _get_llm() -> BaseChatModel:
    """Get or create the shared LLM instance (OpenAI or Groq)."""
    global _llm
    if _llm is None:
        _llm = _create_llm()
    return _llm


def _get_memory_manager() -> MemoryManager:
    """Get or create the shared memory manager."""
    global _memory_manager
    if _memory_manager is None:
        _memory_manager = MemoryManager()
    return _memory_manager


def get_tool_registry() -> ToolRegistry:
    """Get or create the shared tool registry."""
    global _tool_registry
    if _tool_registry is None:
        from app.tools.base import create_default_registry
        _tool_registry = create_default_registry()
    return _tool_registry


def reset_shared_resources() -> None:
    """Reset shared resources (useful for testing)."""
    global _llm, _memory_manager, _tool_registry
    _llm = None
    _memory_manager = None
    _tool_registry = None


# ---------------------------------------------------------------------------
# Node: input_preprocessor
# ---------------------------------------------------------------------------

def input_preprocessor(state: AgentState) -> dict[str, Any]:
    """
    Process and validate user input before planning.

    - Extracts the user goal from the latest message
    - Cleans and normalizes input
    - Initializes iteration tracking
    """
    console.log("[bold blue]━━━ Input Preprocessor ━━━[/bold blue]")

    messages = state.get("messages", [])
    user_goal = state.get("user_goal", "")

    # If no explicit goal set, extract from latest human message
    if not user_goal and messages:
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                user_goal = msg.content.strip()
                break

    if not user_goal:
        return {
            "error": "No user goal provided",
            "should_continue": False,
        }

    console.log(f"  Goal: {user_goal[:100]}{'...' if len(user_goal) > 100 else ''}")

    return {
        "user_goal": user_goal,
        "error": None,
        "iteration_count": state.get("iteration_count", 0),
    }


# ---------------------------------------------------------------------------
# Node: planner
# ---------------------------------------------------------------------------

def planner(state: AgentState) -> dict[str, Any]:
    """
    Decompose the user goal into an execution plan.

    Uses the LLM to break down the goal into numbered steps,
    each specifying what tool (if any) is needed.
    """
    console.log("[bold blue]━━━ Planner ━━━[/bold blue]")

    llm = _get_llm()
    registry = get_tool_registry()
    tool_descriptions = "\n".join(
        f"- {t.name}: {t.description}" for t in registry.list_tools()
    )

    # Build planning prompt
    existing_plan = state.get("current_plan", [])
    step_history = state.get("step_history", [])
    memory_summary = state.get("memory_summary", "")

    context_parts = []
    if memory_summary:
        context_parts.append(f"Previous context summary:\n{memory_summary}")
    if step_history:
        history_text = "\n".join(
            f"  Step {s.step_number}: [{s.node_name}] {s.action} → {s.validation_status or 'done'}"
            if isinstance(s, StepRecord) else
            f"  Step {s['step_number']}: [{s['node_name']}] {s['action']} → {s.get('validation_status', 'done')}"
            for s in step_history[-5:]  # Last 5 steps for context
        )
        context_parts.append(f"Recent execution history:\n{history_text}")

    context_clause = "\n\n".join(context_parts) if context_parts else "No prior context."

    retry_info = ""
    if state.get("needs_retry"):
        retry_info = f"\n\nPrevious attempt failed: {state.get('retry_reason', 'unknown')}. Please revise the plan."

    plan_prompt = f"""You are a planning agent. Decompose the user's goal into clear, actionable steps.

Available tools:
{tool_descriptions}

Context:
{context_clause}
{retry_info}

User goal: {state['user_goal']}

Return a JSON array of steps. Each step must have:
- "step_number": integer
- "description": what to do
- "tool_needed": tool name or null if no tool needed

Keep the plan concise (3-8 steps). Only use tools when genuinely needed.
Return ONLY the JSON array, no other text."""

    try:
        response = llm.invoke([HumanMessage(content=plan_prompt)])
        plan_text = response.content.strip()

        # Extract JSON from response (handle markdown code blocks)
        if "```" in plan_text:
            plan_text = plan_text.split("```")[1]
            if plan_text.startswith("json"):
                plan_text = plan_text[4:]
            plan_text = plan_text.strip()

        plan_data = json.loads(plan_text)
        plan_steps = [
            PlanStep(
                step_number=step.get("step_number", i + 1),
                description=step["description"],
                tool_needed=step.get("tool_needed"),
            )
            for i, step in enumerate(plan_data)
        ]

        console.log(f"  Plan created with {len(plan_steps)} steps:")
        for step in plan_steps:
            tool_tag = f" [{step.tool_needed}]" if step.tool_needed else ""
            console.log(f"    {step.step_number}. {step.description}{tool_tag}")

        return {
            "current_plan": plan_steps,
            "current_step": 0,
            "needs_retry": False,
            "retry_reason": None,
            "error": None,
        }

    except Exception as e:
        console.log(f"[red]  Planning failed: {e}[/red]")
        # Fallback: create a simple single-step plan
        return {
            "current_plan": [
                PlanStep(
                    step_number=1,
                    description=f"Directly address the user's goal: {state['user_goal']}",
                    tool_needed=None,
                )
            ],
            "current_step": 0,
            "error": None,
        }


# ---------------------------------------------------------------------------
# Node: tool_router
# ---------------------------------------------------------------------------

def tool_router(state: AgentState) -> dict[str, Any]:
    """
    Determine which tool to use for the current step.

    Examines the current plan step and validates tool selection
    against the available tool registry.
    """
    console.log("[bold blue]━━━ Tool Router ━━━[/bold blue]")

    plan = state.get("current_plan", [])
    current_step_idx = state.get("current_step", 0)

    if current_step_idx >= len(plan):
        console.log("  No more steps to execute")
        return {"selected_tool": None, "should_continue": False}

    step = plan[current_step_idx]
    if isinstance(step, dict):
        step = PlanStep(**step)

    registry = get_tool_registry()
    available_tools = registry.list_names()

    tool_name = step.tool_needed

    if tool_name and tool_name not in available_tools:
        # Try to correct common tool name mismatches
        llm = _get_llm()
        correction_prompt = f"""The planner selected tool '{tool_name}' but it doesn't exist.
Available tools: {available_tools}
Step description: {step.description}

Return ONLY the correct tool name from the available list, or 'none' if no tool is needed."""

        try:
            response = llm.invoke([HumanMessage(content=correction_prompt)])
            corrected = response.content.strip().lower().strip("'\"")
            if corrected in available_tools:
                console.log(f"  Corrected tool: {tool_name} → {corrected}")
                tool_name = corrected
            else:
                tool_name = None
                console.log(f"  Tool '{tool_name}' not found, proceeding without tool")
        except Exception:
            tool_name = None

    # Prepare tool input using LLM
    tool_input = None
    if tool_name:
        llm = _get_llm()
        tool_def = registry.get(tool_name)
        if tool_def:
            input_prompt = f"""Extract the tool input parameters for the '{tool_name}' tool.

Tool description: {tool_def.definition.description}
Parameters schema: {json.dumps(tool_def.definition.parameters_schema)}
Step description: {step.description}
User goal: {state.get('user_goal', '')}

Return ONLY a valid JSON object with the required parameters."""

            try:
                response = llm.invoke([HumanMessage(content=input_prompt)])
                input_text = response.content.strip()
                if "```" in input_text:
                    input_text = input_text.split("```")[1]
                    if input_text.startswith("json"):
                        input_text = input_text[4:]
                    input_text = input_text.strip()
                tool_input = input_text
            except Exception as e:
                console.log(f"  [yellow]Warning: Could not generate tool input: {e}[/yellow]")

    console.log(f"  Step {current_step_idx + 1}: {step.description}")
    console.log(f"  Selected tool: {tool_name or 'none'}")
    if tool_input:
        console.log(f"  Tool input: {tool_input[:100]}...")

    return {
        "selected_tool": tool_name,
        "tool_input": tool_input,
        "validation_status": None,
    }


# ---------------------------------------------------------------------------
# Node: web_search_tool
# ---------------------------------------------------------------------------

def web_search_tool(state: AgentState) -> dict[str, Any]:
    """Execute the web search tool."""
    console.log("[bold green]━━━ Web Search Tool ━━━[/bold green]")
    return _execute_tool(state, "web_search")


# ---------------------------------------------------------------------------
# Node: calculator_tool
# ---------------------------------------------------------------------------

def calculator_tool(state: AgentState) -> dict[str, Any]:
    """Execute the calculator tool."""
    console.log("[bold green]━━━ Calculator Tool ━━━[/bold green]")
    return _execute_tool(state, "calculator")


# ---------------------------------------------------------------------------
# Node: structured_data_tool
# ---------------------------------------------------------------------------

def structured_data_tool(state: AgentState) -> dict[str, Any]:
    """Execute the structured data tool."""
    console.log("[bold green]━━━ Structured Data Tool ━━━[/bold green]")
    return _execute_tool(state, "structured_data")


def _execute_tool(state: AgentState, tool_name: str) -> dict[str, Any]:
    """Common tool execution logic."""
    registry = get_tool_registry()

    try:
        input_str = state.get("tool_input", "{}")
        if isinstance(input_str, str):
            inputs = json.loads(input_str)
        else:
            inputs = input_str or {}
    except json.JSONDecodeError:
        inputs = {"query": state.get("tool_input", ""), "expression": state.get("tool_input", "")}

    result = registry.execute(tool_name, inputs)

    console.log(f"  Status: {result.status}")
    if result.is_success():
        output_preview = str(result.outputs)[:200]
        console.log(f"  Output: {output_preview}...")

    return {
        "tool_output": result.to_message_content(),
        "validation_status": "pending",
        "messages": state.get("messages", []) + [
            AIMessage(content=result.to_message_content())
        ],
    }


# ---------------------------------------------------------------------------
# Node: tool_result_validator
# ---------------------------------------------------------------------------

def tool_result_validator(state: AgentState) -> dict[str, Any]:
    """
    Validate tool output quality and relevance.

    Checks that:
    1. Tool produced output (not empty/error)
    2. Output is relevant to the current step
    3. Output can be used to progress toward the goal
    """
    console.log("[bold blue]━━━ Tool Result Validator ━━━[/bold blue]")

    tool_output = state.get("tool_output", "")

    if not tool_output or "Error:" in tool_output:
        console.log("  [red]Validation: INVALID — tool produced an error[/red]")
        error_count = state.get("error_count", 0) + 1
        return {
            "validation_status": "invalid",
            "needs_retry": error_count < state.get("max_errors", 3),
            "retry_reason": f"Tool error: {tool_output[:200]}",
            "error_count": error_count,
        }

    # Use LLM to assess relevance
    llm = _get_llm()
    plan = state.get("current_plan", [])
    current_step_idx = state.get("current_step", 0)
    step_desc = ""
    if current_step_idx < len(plan):
        step = plan[current_step_idx]
        step_desc = step.description if isinstance(step, PlanStep) else step.get("description", "")

    validation_prompt = f"""Assess if this tool output is valid and relevant.

Step description: {step_desc}
User goal: {state.get('user_goal', '')}
Tool output: {tool_output[:500]}

Respond with ONLY 'valid' or 'invalid'. If the output contains useful information related to the step, say 'valid'."""

    try:
        response = llm.invoke([HumanMessage(content=validation_prompt)])
        status = response.content.strip().lower()
        is_valid = "valid" in status and "invalid" not in status
    except Exception:
        is_valid = True  # Default to valid on LLM failure

    if is_valid:
        console.log("  [green]Validation: VALID[/green]")
        # Record the step
        step_record = StepRecord(
            step_number=current_step_idx + 1,
            node_name=state.get("selected_tool", "unknown"),
            action=step_desc,
            tool_used=state.get("selected_tool"),
            tool_input=state.get("tool_input"),
            tool_output=tool_output[:300],
            validation_status="valid",
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        return {
            "validation_status": "valid",
            "step_history": state.get("step_history", []) + [step_record],
            "current_step": current_step_idx + 1,
            "needs_retry": False,
            "error": None,
        }
    else:
        console.log("  [red]Validation: INVALID[/red]")
        error_count = state.get("error_count", 0) + 1
        return {
            "validation_status": "invalid",
            "needs_retry": error_count < state.get("max_errors", 3),
            "retry_reason": "Tool output was not relevant to the current step",
            "error_count": error_count,
        }


# ---------------------------------------------------------------------------
# Node: memory_summarizer
# ---------------------------------------------------------------------------

def memory_summarizer(state: AgentState) -> dict[str, Any]:
    """
    Summarize conversation history if it exceeds token limits.

    Uses the MemoryManager to progressively compress older messages
    while keeping recent context verbatim.
    """
    console.log("[bold blue]━━━ Memory Summarizer ━━━[/bold blue]")

    memory = _get_memory_manager()
    messages = state.get("messages", [])

    if memory.should_summarize(messages):
        summary, trimmed_messages = memory.summarize_messages(messages)
        stats = memory.get_stats()
        console.log(f"  Summarized: {len(messages)} → {len(trimmed_messages)} messages")
        return {
            "memory_summary": summary,
            "messages": trimmed_messages,
            "memory_stats": stats,
        }
    else:
        console.log("  No summarization needed")
        return {
            "memory_stats": memory.get_stats(),
        }


# ---------------------------------------------------------------------------
# Node: response_generator
# ---------------------------------------------------------------------------

def response_generator(state: AgentState) -> dict[str, Any]:
    """
    Generate the final response based on accumulated context.

    Synthesizes tool outputs, plan execution results, and conversation
    history into a coherent response for the user.
    """
    console.log("[bold blue]━━━ Response Generator ━━━[/bold blue]")

    llm = _get_llm()
    memory = _get_memory_manager()

    # Gather context
    step_history = state.get("step_history", [])
    history_text = ""
    if step_history:
        parts = []
        for s in step_history:
            if isinstance(s, StepRecord):
                parts.append(f"Step {s.step_number} [{s.tool_used or 'reasoning'}]: {s.action}\nResult: {s.tool_output or 'completed'}")
            else:
                parts.append(f"Step {s['step_number']} [{s.get('tool_used', 'reasoning')}]: {s['action']}\nResult: {s.get('tool_output', 'completed')}")
        history_text = "\n\n".join(parts)

    system_prompt = f"""You are a helpful AI assistant. Generate a comprehensive, well-structured response to the user's goal.

User goal: {state.get('user_goal', '')}

Execution trace:
{history_text or 'No tools were used — respond directly.'}

Memory summary: {state.get('memory_summary', 'None')}

Instructions:
- Synthesize all gathered information into a clear, complete response
- Reference specific data and sources when available
- Be thorough but concise
- Use markdown formatting for readability"""

    # Prepare messages with memory context
    messages = memory.prepare_context(
        state.get("messages", []),
        system_prompt=system_prompt,
    )

    try:
        response = llm.invoke(messages)
        final_answer = response.content

        console.log(f"  Generated response ({len(final_answer)} chars)")

        return {
            "final_answer": final_answer,
            "messages": state.get("messages", []) + [
                AIMessage(content=final_answer)
            ],
        }
    except Exception as e:
        console.log(f"  [red]Response generation failed: {e}[/red]")
        return {
            "final_answer": f"I encountered an error generating the response: {e}",
            "error": str(e),
        }


# ---------------------------------------------------------------------------
# Node: end_or_continue_decision
# ---------------------------------------------------------------------------

def end_or_continue_decision(state: AgentState) -> dict[str, Any]:
    """
    Decide whether to continue execution or end.

    Checks:
    1. Have all plan steps been completed?
    2. Has max iteration limit been reached?
    3. Is there an unrecoverable error?
    """
    console.log("[bold blue]━━━ End/Continue Decision ━━━[/bold blue]")

    iteration = state.get("iteration_count", 0) + 1
    max_iter = state.get("max_iterations", 15)
    current_step = state.get("current_step", 0)
    plan = state.get("current_plan", [])
    error = state.get("error")
    error_count = state.get("error_count", 0)
    max_errors = state.get("max_errors", 3)

    # Check termination conditions
    if error_count >= max_errors:
        console.log(f"  [red]STOPPING: Max errors reached ({error_count}/{max_errors})[/red]")
        return {"should_continue": False, "iteration_count": iteration}

    if iteration >= max_iter:
        console.log(f"  [yellow]STOPPING: Max iterations reached ({iteration}/{max_iter})[/yellow]")
        return {"should_continue": False, "iteration_count": iteration}

    if current_step >= len(plan):
        console.log(f"  [green]STOPPING: All {len(plan)} plan steps completed[/green]")
        return {"should_continue": False, "iteration_count": iteration}

    console.log(f"  CONTINUING: Step {current_step + 1}/{len(plan)}, Iteration {iteration}/{max_iter}")
    return {"should_continue": True, "iteration_count": iteration}
