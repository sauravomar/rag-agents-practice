import json
import math

from openai.types.responses import FunctionToolParam

def multiply(a: int | float, b: int | float) -> int | float:
    """this function is going to take an input, and then it is going to multiply it by another input. and return the multiplication result"""
    return a * b


def add(a: int | float, b: int | float) -> int | float:
    """this function is going to take an input, and then it is going to add it to another input. and return the addition result"""
    return a + b

MULTIPLY_TOOL: FunctionToolParam = {
    "type": "function",
    "name": "multiply",
    "description": multiply.__doc__,
    "parameters": {
        "type": "object",
        "properties": {
            "a": {"type": "number", "description": "The first factor."},
            "b": {"type": "number", "description": "The second factor."},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    },
    "strict": True,
}

ADD_TOOL: FunctionToolParam = {
    "type": "function",
    "name": "add",
    "description": add.__doc__,
    "parameters": {
        "type": "object",
        "properties": {
            "a": {"type": "number", "description": "The first addend."},
            "b": {"type": "number", "description": "The second addend."},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    },
    "strict": True,
}


def execute_tool(name: str, arguments: str) -> str:
    functions = {"multiply": multiply, "add": add}
    if name not in functions:
        raise ValueError(f"Unknown tool: {name}")

    values = json.loads(arguments)
    if not isinstance(values, dict) or set(values) != {"a", "b"}:
        raise ValueError(f"{name} requires exactly two arguments: a and b.")

    a, b = values["a"], values["b"]
    for value in (a, b):
        if type(value) not in (int, float):
            raise ValueError(f"{name} arguments must be numbers, not booleans.")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{name} arguments must be finite numbers.")

    return json.dumps(functions[name](a, b), allow_nan=False)