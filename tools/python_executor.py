import ast
import operator

from langchain_core.tools import tool


FUNCTIONS = {
    "abs": abs,
    "len": len,
    "max": max,
    "min": min,
    "round": round,
    "sorted": sorted,
    "sum": sum,
}
ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def _evaluate_expression(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        function = FUNCTIONS.get(node.func.id)
        if function is not None:
            return function(*(_evaluate_expression(arg) for arg in node.args))

    if isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
        left = _evaluate_expression(node.left)
        right = _evaluate_expression(node.right)
        if type(left) in (int, float) and type(right) in (int, float):
            result = ARITHMETIC[type(node.op)](left, right)
            if abs(result) <= 1e100:
                return result
        raise ValueError("Arithmetic requires numbers and a bounded result.")

    # Literal parsing cannot execute Python statements or look up names.
    return ast.literal_eval(node)


@tool
def python_executor(code: str) -> str:
    """Evaluate one Python-style expression with literals and basic arithmetic.
    Allowed functions are abs, len, max, min, round, sorted, and sum.
    A single print call around the expression is optional.
    """
    if len(code) > 3000:
        return "Python expression is too long."

    try:
        expression = ast.parse(code.strip(), mode="eval").body
        if sum(1 for _ in ast.walk(expression)) > 256:
            return "Python expression is too complex."
        if (
            isinstance(expression, ast.Call)
            and isinstance(expression.func, ast.Name)
            and expression.func.id == "print"
            and len(expression.args) == 1
            and not expression.keywords
        ):
            expression = expression.args[0]

        return str(_evaluate_expression(expression))[:10000]
    except (SyntaxError, TypeError, ValueError, ArithmeticError):
        return "Unsupported Python operation or invalid expression."
