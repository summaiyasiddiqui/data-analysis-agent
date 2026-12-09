# llm.py - the only file that talks to Gemini.
# If we ever switch providers, this is the only file that changes.
import importlib
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from agent.prompts import STARTER_QUESTIONS_PROMPT, SYSTEM_PROMPT

load_dotenv()
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Created on first use, not at import: importing this module (in tests, or before the
# key is configured) must not need an API key.
_client = None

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


class LLMError(Exception):
    """An LLM problem whose message is safe to show to the user."""


class EmptyReplyError(LLMError):
    """The model answered, but with nothing usable: blocked, empty, or a tool call without code.

    Unlike outages, rate limits or a missing key, this is the model's answer to the
    question, so the evaluation counts it as a wrong answer instead of excluding it.
    """


def _network_error_types() -> tuple:
    """Connection and timeout errors. The SDK sends requests with httpx or its fork httpx2,
    depending on what is installed, so we collect TransportError from whichever exists."""
    found = [ConnectionError, TimeoutError]
    for name in ("httpx", "httpx2"):
        try:
            found.append(importlib.import_module(name).TransportError)
        except (ImportError, AttributeError):
            pass
    return tuple(found)


NETWORK_ERRORS = _network_error_types()

# Finish reasons that mean the model's answer was withheld for policy reasons.
BLOCKED_FINISH = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "IMAGE_SAFETY"}


def get_client():
    global _client
    if _client is None:
        try:
            _client = genai.Client()   # reads GEMINI_API_KEY from the environment
        except ValueError:
            # The SDK raises ValueError when no API key is set.
            raise LLMError("No Gemini API key is set. Add GEMINI_API_KEY to .env "
                           "(or to the app's secrets when deployed).")
    return _client


def generate_with_retry(max_attempts: int = 4, **kwargs):
    for attempt in range(max_attempts):
        last = attempt == max_attempts - 1
        try:
            return get_client().models.generate_content(**kwargs)
        except errors.ServerError:
            # 503 etc.: temporary, so wait longer after each failure (2s, 4s, 8s).
            if last:
                raise LLMError("The AI service is busy right now. Please try again in a minute.")
        except NETWORK_ERRORS:
            # No connection or a timeout: often temporary too, so retry the same way.
            if last:
                raise LLMError("Could not reach the AI service. Check your internet "
                               "connection and try again.")
        except errors.ClientError as e:
            # 4xx errors won't fix themselves, so we don't retry them.
            # (eval/run_eval.py looks for "usage limit" in this message: keep the wording.)
            if e.code == 429:
                raise LLMError("The free usage limit was reached. Please wait a minute and try again.")
            raise LLMError("The AI service rejected the request. Check the API key and model name in .env.")
        except errors.APIError:
            # Any other API status the SDK doesn't classify as client or server error.
            raise LLMError("The AI service returned an unexpected error. Please try again.")
        time.sleep(2 ** (attempt + 1))


def _tokens(response) -> tuple:
    usage = response.usage_metadata   # can be missing, e.g. on a blocked request
    if usage is None:
        return (0, 0)
    return (usage.prompt_token_count or 0, usage.candidates_token_count or 0)


def _check_not_blocked(response):
    feedback = response.prompt_feedback
    blocked = feedback is not None and feedback.block_reason
    if not blocked and response.candidates:
        reason = response.candidates[0].finish_reason
        blocked = reason is not None and getattr(reason, "name", str(reason)) in BLOCKED_FINISH
    if blocked:
        raise EmptyReplyError("The AI service declined to answer this request. Try rephrasing the question.")


def _text_or_error(response) -> str:
    """The reply text, or a friendly LLMError if the reply is blocked or empty."""
    _check_not_blocked(response)
    text = response.text
    if not text or not text.strip():
        raise EmptyReplyError("The AI service returned an empty answer. Please try again.")
    return text


def _history_to_contents(history: list) -> list:
    """Turn earlier turns into alternating user/model messages."""
    contents = []
    for turn in history:
        contents.append(types.Content(role="user", parts=[types.Part(text=turn["question"])]))
        if turn.get("code"):
            note = f"I ran this code:\n{turn['code']}\n"
            if turn.get("error"):
                note += f"It failed with: {turn['error']}"
            else:
                note += f"Result:\n{(turn.get('output') or '')[:500]}"
        else:
            note = turn.get("text") or "(no answer)"
        contents.append(types.Content(role="model", parts=[types.Part(text=note)]))
    return contents


def ask_for_code(question: str, data_context: str, history: list | None = None,
                 failures: list | None = None) -> dict:
    # The data context is stable, so it lives in the system instruction.
    system = f"{SYSTEM_PROMPT}\n\nData context:\n{data_context}"
    contents = _history_to_contents(history or [])
    contents.append(types.Content(role="user", parts=[types.Part(text=question)]))

    # Earlier failed attempts for THIS question: show the model its own code and the error.
    for f in failures or []:
        contents.append(types.Content(role="model", parts=[types.Part(
            text=f"I ran this code:\n{f['code']}\nIt failed with: {f['error']}")]))
        contents.append(types.Content(role="user", parts=[types.Part(
            text="That code failed. Fix the problem and call run_python again with corrected code.")]))

    response = generate_with_retry(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=[RUN_PYTHON])],
        ),
    )

    tokens = _tokens(response)

    calls = response.function_calls  # list of tool calls, or None
    if calls:
        code = (calls[0].args or {}).get("code")
        if not isinstance(code, str) or not code.strip():
            raise EmptyReplyError("The AI service returned an incomplete answer. Please try again.")
        return {"code": code, "text": None, "tokens": tokens}
    return {"code": None, "text": _text_or_error(response), "tokens": tokens}


def summarize_result(question: str, output: str) -> dict:
    """Second LLM call: turn the raw printed result into a short plain-English answer."""
    prompt = (
        f"Question: {question}\n\nResult from the analysis:\n{output[:2000]}\n\n"
        "Write a 1-3 sentence plain-English answer for a non-technical user. "
        "Use only numbers that appear in the result. Do not invent anything. "
        "Describe only what the result actually shows. If the result does not answer "
        "the question (for example it only lists unrelated values), say that the data "
        "cannot answer it instead of guessing. "
        "If the result starts with an 'Assumption:' line, mention that assumption."
    )
    response = generate_with_retry(model=MODEL, contents=prompt)
    return {"text": _text_or_error(response), "tokens": _tokens(response)}


def suggest_questions(data_context: str) -> dict:
    """Third kind of call, made once per uploaded file: starter questions as raw JSON text.

    Only one attempt: suggestions are optional, so an outage must not keep the page waiting
    through the 2s/4s/8s retries. The caller (agent/starters.py) parses the text defensively.
    """
    response = generate_with_retry(
        max_attempts=1,
        model=MODEL,
        contents=f"{STARTER_QUESTIONS_PROMPT}\nData context:\n{data_context}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema={"type": "array", "items": {"type": "string"}},
        ),
    )
    return {"text": _text_or_error(response), "tokens": _tokens(response)}


# Test: python -m agent.llm   (run from the project root)
if __name__ == "__main__":
    import pandas as pd
    from agent.context import build_data_context

    df = pd.read_csv("sample_data/sales.csv")
    context = build_data_context(df)

    first = ask_for_code("What is the total revenue by region?", context)
    print("CODE 1:\n", first["code"])

    history = [{"question": "What is the total revenue by region?",
                "code": first["code"], "output": "(result omitted)"}]
    second = ask_for_code("Now break that down by product", context, history)
    print("\nCODE 2 (follow-up):\n", second["code"])