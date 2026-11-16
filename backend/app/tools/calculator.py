"""Deterministic, safe arithmetic tool.

`eval` is never used: the expression is parsed with `ast` and only a whitelist
of node types is evaluated, so a prompt-injected expression cannot reach the
interpreter.
"""

from __future__ import annotations

import ast
import operator
from typing import Any, Callable

from langchain_core.tools import tool

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

MAX_EXPRESSION = 200
MAX_POWER = 12


class SafeMathError(ValueError):
    pass


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise SafeMathError("Chỉ hỗ trợ số.")
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_POWER:
            raise SafeMathError(f"Số mũ tối đa là {MAX_POWER}.")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    raise SafeMathError(f"Biểu thức không được phép: {type(node).__name__}")


def safe_eval(expression: str) -> float:
    if len(expression) > MAX_EXPRESSION:
        raise SafeMathError("Biểu thức quá dài.")
    tree = ast.parse(expression, mode="eval")
    return _eval(tree)


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression (+ - * / % ** and parentheses).

    Use this for any exact calculation instead of doing mental math.
    """
    try:
        value = safe_eval(expression)
    except SafeMathError as exc:
        return f"calculator error: {exc}"
    except SyntaxError:
        return f"calculator error: biểu thức không hợp lệ: {expression!r}"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{expression} = {value}"
