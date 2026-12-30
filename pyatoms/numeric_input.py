# SPDX-License-Identifier: GPL-3.0-or-later
import ast
import math
import operator


# originally used eval() instead of float() so users could enter expressions like 3.2-1.9
# issue with eval() -> can execute arbitrary python code (see warning below)
# https://docs.python.org/3/library/functions.html#eval

# considered ast.literal_eval() but it doesnt support general arithmetic expressions
# https://docs.python.org/3/library/ast.html#ast.literal_eval

# instead use ast.parse() and only allow the operations/functions we actually need
# https://docs.python.org/3/library/ast.html#ast.parse


# supported arithmetic operations
binary_operations = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow
}

unary_operations = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg
}

constants = {
    "pi": math.pi,
    "e": math.e
}

functions = {
    "abs": abs,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "arcsin": math.asin,
    "arccos": math.acos,
    "arctan": math.atan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "degrees": math.degrees,
    "radians": math.radians
}


def finiteNumber(value):
    # only accept real numbers (no complex numbers, booleans, etc)
    if type(value) not in (int, float):
        raise ValueError("Expected a real number.")

    value = float(value)

    # dont allow inf or nan
    if not math.isfinite(value):
        raise ValueError("Expected a finite number.")

    return value


def getName(node):
    if isinstance(node, ast.Name):
        return node.id

    # allow expressions like np.pi and np.sqrt(3)
    # only the constants/functions defined above, not arbitrary numpy/math functions
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id in ("np", "math"):
            return node.attr

    raise ValueError("Unsupported name.")


def evaluateExpression(node):
    # numerical values
    if isinstance(node, ast.Constant):
        return finiteNumber(node.value)

    # constants like pi and e
    if isinstance(node, (ast.Name, ast.Attribute)):
        name = getName(node)

        if name in constants:
            return constants[name]

    # operations involving two values (addition, multiplication, etc)
    if isinstance(node, ast.BinOp):
        operation = binary_operations.get(type(node.op))

        if operation is not None:
            left = evaluateExpression(node.left)
            right = evaluateExpression(node.right)
            return finiteNumber(operation(left, right))

    # operations involving one value (e.g. negative numbers)
    if isinstance(node, ast.UnaryOp):
        operation = unary_operations.get(type(node.op))

        if operation is not None:
            return finiteNumber(operation(evaluateExpression(node.operand)))

    # only allow the mathematical functions defined above
    if isinstance(node, ast.Call):
        name = getName(node.func)

        if name in functions and len(node.args) == 1 and not node.keywords:
            return finiteNumber(functions[name](evaluateExpression(node.args[0])))

    raise ValueError("Unsupported numerical expression.")


def parseExpression(text):
    text = text.strip()

    # limit the length/complexity of the input
    if not text or len(text) > 256:
        raise ValueError("Invalid expression length.")

    expression = ast.parse(text, mode="eval")

    if len(list(ast.walk(expression))) > 128:
        raise ValueError("Expression is too complex.")

    return expression.body


def parseNumber(text):
    """
    evaluate a numerical expression without executing arbitrary python code
    """
    try:
        return evaluateExpression(parseExpression(text))

    except (SyntaxError, ValueError, TypeError, ArithmeticError, RecursionError):
        raise ValueError("Expected a finite real number or numerical expression.") from None


def parseCoordinatePair(text):
    """
    same idea as parseNumber but for two coordinates (e.g. the image center)
    """
    try:
        node = parseExpression(text)

        if not isinstance(node, (ast.Tuple, ast.List)) or len(node.elts) != 2:
            raise ValueError

        return tuple(evaluateExpression(item) for item in node.elts)

    except (SyntaxError, ValueError, TypeError, ArithmeticError, RecursionError):
        raise ValueError("Expected a pair of finite real numbers.") from None