# llm.py - the only file that talks to Gemini.
# If we ever switch providers, this is the only file that changes.
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from agent.prompts import SYSTEM_PROMPT
import time
from google.genai import errors
load_dotenv()
client = genai.Client()
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# A "tool" is a function the model can ask us to run. We describe it here.
# The model never runs anything: it returns the arguments, and WE decide what to do.
RUN_PYTHON = {
    "name": "run_python",
    "description": "Run Python code on the DataFrame df and return what it prints.",
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Python code using df, pd, np, px."}
        },
        "required": ["code"],
    },
}

def generate_with_retry(**kwargs):
    # 503 means "try again later", so we wait a bit longer after each failure.
    for attempt in range(4):
        try:
            return client.models.generate_content(**kwargs)
        except errors.ServerError:
            if attempt == 3:
                raise  # give up after 4 tries
            time.sleep(2 ** (attempt + 1))  # waits 2s, 4s, 8s
def ask_for_code(question: str, data_context: str) -> dict:
    prompt = f"Data context:\n{data_context}\n\nQuestion: {question}"

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(function_declarations=[RUN_PYTHON])],
        ),
    )

    usage = response.usage_metadata
    tokens = (usage.prompt_token_count, usage.candidates_token_count)

    calls = response.function_calls  # list of tool calls, or None
    if calls:
        return {"code": calls[0].args["code"], "text": None, "tokens": tokens}
    return {"code": None, "text": response.text, "tokens": tokens}


# Test: python -m agent.llm   (run from the project root)
if __name__ == "__main__":
    import pandas as pd
    from agent.context import build_data_context

    df = pd.read_csv("sample_data/sales.csv")
    context = build_data_context(df)

    for q in ["What is the total revenue by region?",
              "Show monthly revenue as a line chart",
              "Who is the president of France?"]:
        result = ask_for_code(q, context)
        print("\nQ:", q)
        print("CODE:\n", result["code"] if result["code"] else "(none)")
        print("TEXT:", result["text"])
        print("TOKENS (in, out):", result["tokens"])