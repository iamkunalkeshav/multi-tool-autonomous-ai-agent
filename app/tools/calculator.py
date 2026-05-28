"""
Calculator tool — safe arithmetic and basic statistics.

Uses Python's `ast` module for safe expression evaluation,
preventing arbitrary code execution while supporting common
math operations.
"""

from __future__ import annotations

import ast
import math
import operator
import statistics
from typing import Any

from app.models.tool_models import ToolDefinition, ToolResponse
from app.tools.base import BaseTool

# Allowed operators for safe evaluation
_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Safe math functions available in expressions
_SAFE_FUNCTIONS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pi": math.pi,
    "e": math.e,
    "ceil": math.ceil,
    "floor": math.floor,
    "pow": pow,
    # Statistics
    "mean": statistics.mean,
    "median": statistics.median,
    "stdev": statistics.stdev,
    "variance": statistics.variance,
    "mode": statistics.mode,
}


def _safe_eval_node(node: ast.AST) -> Any:
    """Recursively evaluate an AST node with safety restrictions."""
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, complex)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value)}")
    elif isinstance(node, ast.BinOp):
        op_func = _SAFE_OPERATORS.get(type(node.op))
        if op_func is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        return op_func(left, right)
    elif isinstance(node, ast.UnaryOp):
        op_func = _SAFE_OPERATORS.get(type(node.op))
        if op_func is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_func(_safe_eval_node(node.operand))
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCTIONS:
            func = _SAFE_FUNCTIONS[node.func.id]
            args = [_safe_eval_node(arg) for arg in node.args]
            return func(*args)
        raise ValueError(f"Unsupported function call: {ast.dump(node.func)}")
    elif isinstance(node, ast.Name):
        if node.id in _SAFE_FUNCTIONS:
            val = _SAFE_FUNCTIONS[node.id]
            if isinstance(val, (int, float)):
                return val
        raise ValueError(f"Unknown variable: {node.id}")
    elif isinstance(node, ast.List):
        return [_safe_eval_node(el) for el in node.elts]
    elif isinstance(node, ast.Tuple):
        return tuple(_safe_eval_node(el) for el in node.elts)
    else:
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def safe_calculate(expression: str) -> float | int | list:
    """
    Safely evaluate a mathematical expression.

    Supports arithmetic, basic math functions, and statistics
    while preventing arbitrary code execution.
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        return _safe_eval_node(tree)
    except (SyntaxError, ValueError) as e:
        raise ValueError(f"Invalid expression '{expression}': {e}") from e


class CalculatorTool(BaseTool):
    """
    Calculator tool for safe arithmetic and basic statistics.

    Supports: +, -, *, /, //, %, **
    Functions: sqrt, log, sin, cos, tan, abs, round, min, max, sum
    Statistics: mean, median, stdev, variance, mode
    Constants: pi, e
    """

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="calculator",
            description=(
                "Perform mathematical calculations, arithmetic, and basic statistics. "
                "Supports expressions like '2 + 3 * 4', 'sqrt(144)', 'mean([10, 20, 30])', "
                "'log(100)', and standard math operations. Use this for any numeric computation."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression to evaluate (e.g., '2 + 3 * 4')",
                    },
                },
                "required": ["expression"],
            },
            examples=[
                "Calculate 15% of 280",
                "What is the square root of 256?",
                "Find the mean of [10, 20, 30, 40, 50]",
                "Compute 2^10",
                "What is sin(pi / 4)?",
            ],
        )

    def _execute(self, inputs: dict[str, Any]) -> ToolResponse:
        expression = inputs.get("expression", "")

        if not expression.strip():
            return ToolResponse(
                status="error",
                tool_name="calculator",
                inputs=inputs,
                confidence=0.0,
                error="Empty expression provided",
            )

        try:
            result = safe_calculate(expression)
            return ToolResponse(
                status="success",
                tool_name="calculator",
                inputs=inputs,
                outputs=str(result),
                confidence=1.0,
                metadata={"result_type": type(result).__name__},
            )
        except ValueError as e:
            return ToolResponse(
                status="error",
                tool_name="calculator",
                inputs=inputs,
                confidence=0.0,
                error=str(e),
            )
        except ZeroDivisionError:
            return ToolResponse(
                status="error",
                tool_name="calculator",
                inputs=inputs,
                confidence=0.0,
                error="Division by zero",
            )
        except OverflowError:
            return ToolResponse(
                status="error",
                tool_name="calculator",
                inputs=inputs,
                confidence=0.0,
                error="Result too large to compute (overflow)",
            )
