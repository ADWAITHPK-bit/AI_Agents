import ast
import operator
import re

import sympy as sp
from langchain_core.tools import tool


FUNCTIONS = {
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "log": sp.log,
    "exp": sp.exp,
    "abs": sp.Abs,
}
CONSTANTS = {"pi": sp.pi, "E": sp.E}
OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def _evaluate(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        if abs(node.value) > 1e100:
            raise ValueError("Number exceeds the calculation limit.")
        if isinstance(node.value, int):
            return sp.Integer(node.value)
        return sp.Float(node.value)
    if isinstance(node, ast.Name) and node.id in CONSTANTS:
        return CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        operand = _evaluate(node.operand)
        if isinstance(node.op, ast.USub):
            return -operand
        return operand
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and not (right.is_real and abs(right) <= 100):
            raise ValueError("Exponent exceeds the calculation limit.")
        result = OPERATIONS[type(node.op)](left, right)
        if result.is_Rational and max(int(result.p).bit_length(), int(result.q).bit_length()) > 4096:
            raise ValueError("Result exceeds the calculation limit.")
        return result
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        function = FUNCTIONS.get(node.func.id)
        max_arguments = 1
        if node.func.id == "log":
            max_arguments = 2
        if function and 1 <= len(node.args) <= max_arguments:
            args = [_evaluate(arg) for arg in node.args]
            if node.func.id == "exp" and not (args[0].is_real and abs(args[0]) <= 100):
                raise ValueError("Exponent exceeds the calculation limit.")
            return function(*args)
    raise ValueError("Unsupported mathematical operation.")


@tool
def calculator(expression: str) -> str:
    """Evaluate arithmetic, powers, roots, logarithms and trigonometric functions."""
    expression = expression.strip().replace("^", "**")
    if len(expression) > 500:
        return "Expression is too long."
    if not re.fullmatch(r"[0-9a-zA-Z+\-*/()., ]+", expression):
        return "Invalid mathematical expression."

    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 64:
            return "Expression is too complex."
        result = _evaluate(tree.body)
        return f"Exact result: {result}\nNumerical result: {result.evalf()}"
    except (ArithmeticError, SyntaxError, TypeError, ValueError) as error:
        return f"Calculation failed: {error}"
