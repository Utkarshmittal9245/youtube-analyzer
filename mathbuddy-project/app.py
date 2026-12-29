import os
import math
import ast
import operator

from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

# -----------------------------
# Load API Key
# -----------------------------
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

# -----------------------------
# Safe Calculator Tool
# -----------------------------
operators = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

def eval_expr(node):
    if isinstance(node, ast.Constant):
        return node.value

    elif isinstance(node, ast.BinOp):
        return operators[type(node.op)](
            eval_expr(node.left),
            eval_expr(node.right)
        )

    elif isinstance(node, ast.UnaryOp):
        return operators[type(node.op)](
            eval_expr(node.operand)
        )

    else:
        raise TypeError("Unsupported expression")

@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression.
    Examples:
    45*23
    12+18
    2**5
    math.sqrt(144)
    """

    try:
        expression = expression.replace("^", "**")

        if "sqrt" in expression:
            expression = expression.replace("sqrt", "math.sqrt")

        result = eval(
            expression,
            {"__builtins__": None, "math": math},
            {}
        )

        return str(result)

    except Exception as e:
        return f"Error: {e}"


# -----------------------------
# Bind Tool to Gemini
# -----------------------------
llm_with_tools = llm.bind_tools([calculator])

system_prompt = """
You are an AI assistant.

If a calculation is required,
use the calculator tool.

Otherwise answer normally.
"""

# -----------------------------
# Chat Loop
# -----------------------------
while True:

    question = input("\nUser: ")

    if question.lower() == "exit":
        break

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question)
    ]

    response = llm_with_tools.invoke(messages)

    # Tool call
    if response.tool_calls:

        tool_call = response.tool_calls[0]

        print("\nTool Selected:", tool_call["name"])

        tool_result = calculator.invoke(tool_call["args"])

        print("Tool Output:", tool_result)

        messages.append(response)

        from langchain_core.messages import ToolMessage

        messages.append(
            ToolMessage(
                content=tool_result,
                tool_call_id=tool_call["id"]
            )
        )

        final = llm_with_tools.invoke(messages)

        print("\nAssistant:", final.content)

    else:
        print("\nAssistant:", response.content)