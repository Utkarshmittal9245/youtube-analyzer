"""
MathBuddy - A tool-using AI agent that solves word problems with calculator tool and self-reflection
"""

import os
import ast
import operator
import math
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_groq import ChatGroq  # Uncomment if using Groq

# Load environment variables
load_dotenv()

# Get provider and API key
PROVIDER = os.getenv("LLM_PROVIDER", "gemini")

def get_model():
    """Return a configured LangChain chat model"""
    if PROVIDER == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env file")
        return ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",  # or "gemini-1.5-pro"
            api_key=api_key,
            temperature=0
        )
    
        
    else:
        raise ValueError(f"Unsupported provider: {PROVIDER}")

# Safe arithmetic evaluator
def safe_eval(expression: str) -> float:
    """Safely evaluate arithmetic expressions using ast"""
    # Allowed operations
    allowed_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }
    
    # Allowed nodes
    def check_node(node):
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)):
                raise ValueError(f"Unsupported constant: {node.value}")
            return True
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in allowed_ops:
                raise ValueError(f"Unsupported operation: {type(node.op).__name__}")
            return check_node(node.left) and check_node(node.right)
        elif isinstance(node, ast.UnaryOp):
            if type(node.op) not in allowed_ops:
                raise ValueError(f"Unsupported unary operation: {type(node.op).__name__}")
            return check_node(node.operand)
        else:
            raise ValueError(f"Unsupported node type: {type(node).__name__}")
    
    # Parse and evaluate
    try:
        tree = ast.parse(expression, mode='eval')
        if check_node(tree.body):
            # Safe execution
            result = eval(compile(tree, '<string>', 'eval'), {}, {})
            return result
    except Exception as e:
        raise ValueError(f"Invalid expression: {e}")
    raise ValueError("Invalid expression")

@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.
    
    Use this tool for ANY calculation. Give it a mathematical expression as a string.
    Examples:
    - "6 * 5" -> "30"
    - "240 / 15" -> "16.0"
    - "12 * 8" -> "96"
    - "45000 * 0.8" -> "36000.0"
    
    Args:
        expression: A mathematical expression as a string (e.g., "6 * 5")
    
    Returns:
        The calculated result as a string, or an error message if invalid
    """
    try:
        # Clean the expression
        expression = expression.strip()
        if not expression:
            return "Error: Empty expression"
        
        # Evaluate safely
        result = safe_eval(expression)
        
        # Format result nicely
        if isinstance(result, float) and result.is_integer():
            return str(int(result))
        return str(result)
    
    except Exception as e:
        return f"Error: Could not calculate - {str(e)}"

def get_system_prompt():
    """Return the system prompt for MathBuddy"""
    return SystemMessage(content="""You are MathBuddy, a helpful math problem solver.

IMPORTANT RULES:
1. You MUST use the calculator tool for ALL mathematical calculations.
2. Never do math in your head or guess numbers.
3. Break down the problem step by step.
4. Explain your reasoning briefly.
5. Give a clear final answer.

Example process:
- Read the problem carefully
- Identify what needs to be calculated
- Call the calculator tool with the exact expression
- Use the result to give the final answer

Always use the calculator for EVERY calculation.""")

def run_agent(question, max_steps=5):
    """
    Run the agent loop to solve a problem.
    
    Args:
        question: The math word problem to solve
        max_steps: Maximum number of agent steps (prevents infinite loops)
    
    Returns:
        The final answer as a string, or an error message
    """
    # Get model and bind tools
    model = get_model()
    model_with_tools = model.bind_tools([calculator])
    
    # Initialize messages
    messages = [
        get_system_prompt(),
        HumanMessage(content=f"Please solve this problem: {question}")
    ]
    
    # Agent loop
    for step in range(max_steps):
        # Get model response
        response = model_with_tools.invoke(messages)
        messages.append(response)
        
        # Check if the model wants to use tools
        if not hasattr(response, 'tool_calls') or not response.tool_calls:
            # No tool calls - this is the final answer
            return response.content
        
        # Process tool calls
        for tool_call in response.tool_calls:
            # Get the tool name and arguments
            tool_name = tool_call['name']
            tool_args = tool_call['args']
            
            # Only handle calculator tool
            if tool_name == 'calculator':
                expression = tool_args.get('expression', '')
                result = calculator.invoke({'expression': expression})
                
                # Add the tool result as a ToolMessage
                messages.append(ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call['id']
                ))
            else:
                messages.append(ToolMessage(
                    content=f"Error: Unknown tool '{tool_name}'",
                    tool_call_id=tool_call['id']
                ))
    
    # If we reach max steps without a final answer
    return "I apologize, but I wasn't able to solve this problem within the allowed steps. Please try again."

def reflect(question, draft_answer):
    """
    Review and potentially correct the agent's answer.
    
    Args:
        question: The original question
        draft_answer: The agent's draft answer
    
    Returns:
        Tuple of (final_answer, status) where status is 'APPROVED' or 'REVISED'
    """
    model = get_model()
    
    reflection_prompt = f"""You are a strict math checker. Review this answer and either APPROVE it or provide a corrected answer.

Question: {question}
Draft Answer: {draft_answer}

If the answer is correct and complete, respond with only the word: APPROVED
If the answer is incorrect or incomplete, respond with the corrected answer only.

Be strict - check the math carefully. If there's any error, correct it."""
    
    response = model.invoke([HumanMessage(content=reflection_prompt)])
    reflection_result = response.content.strip()
    
    if reflection_result.upper() == "APPROVED":
        return draft_answer, "APPROVED"
    else:
        return reflection_result, "REVISED"

def main():
    """Run MathBuddy on all test questions"""
    
    # Test questions and expected answers
    questions = [
        "A classroom has 6 rows with 5 desks in each row. How many desks in total?",
        "A book has 240 pages. Reading 15 pages a day, how many days to finish?",
        "Pens cost 12 rupees each. How much do 8 pens cost?",
        "A library has 45000 books and 20% are reference-only. How many can be borrowed?"
    ]
    
    expected_answers = ["30", "16", "96 rupees", "36000"]
    
    print("=" * 70)
    print("MATHBUDDY - Tool-Using Agent with Self-Reflection")
    print("=" * 70)
    print(f"Using provider: {PROVIDER}")
    print("=" * 70)
    print()
    
    for i, question in enumerate(questions):
        print(f"Question {i+1}: {question}")
        print("-" * 50)
        
        # Get draft answer from agent
        print("Agent thinking...")
        draft_answer = run_agent(question)
        print(f"Draft Answer: {draft_answer}")
        
        # Apply reflection
        print("Reflecting on answer...")
        final_answer, status = reflect(question, draft_answer)
        print(f"Final Answer: {final_answer}")
        print(f"Status: {status}")
        print(f"Expected: {expected_answers[i]}")
        
        # Check if correct
        if status == "APPROVED":
            print("✅ Answer approved!")
        else:
            print("🔄 Answer was revised and corrected!")
        
        print()
    
    print("=" * 70)
    print("ALL QUESTIONS COMPLETED")
    print("=" * 70)

if __name__ == "__main__":
    main()
#Do I need to run the   .env file for this code and do I need to put double quotes in api key of. Env