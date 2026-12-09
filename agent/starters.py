# starters.py - 3 to 5 suggested starter questions for a newly uploaded file.
# One LLM call per file (app.py caches the result). Never raises: suggestions are optional.
import json
import re

import pandas as pd

from agent import llm

MAX_QUESTIONS = 5
MIN_QUESTIONS = 3
MAX_CHARS = 120
ID_COLUMN = re.compile(r"(^|[_\s])id$", re.I)   # order_id, ID, txn id: not worth summing


def parse_questions(text) -> list:
    """Keep only short, single-line strings from a JSON list. Anything else gives []."""
    if not isinstance(text, str):
        return []
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())   # tolerate a code fence
    try:
        data = json.loads(text)
    except ValueError:
        return []
    if not isinstance(data, list):
        return []
    questions = []
    for item in data:
        if not isinstance(item, str):
            continue
        q = " ".join(item.split())   # one line, single spaces
        if 5 <= len(q) <= MAX_CHARS and q not in questions:
            questions.append(q)
    return questions[:MAX_QUESTIONS]


def fallback_questions(df: pd.DataFrame) -> list:
    """3 generic questions that only use real column names."""
    numeric = [c for c in df.columns
               if pd.api.types.is_numeric_dtype(df[c]) and not ID_COLUMN.search(str(c))]
    category = [c for c in df.columns
                if pd.api.types.is_string_dtype(df[c]) and 2 <= df[c].nunique() <= 30]
    questions = []
    if numeric:
        questions.append(f"What is the total of {numeric[0]}?")
        if category:
            questions.append(f"What is the total of {numeric[0]} for each {category[0]}?")
    elif category:
        questions.append(f"How many rows are there for each {category[0]}?")
    for generic in ("Which columns have missing values, and how many?",
                    "How many rows and columns does the data have?"):
        if len(questions) < MIN_QUESTIONS:
            questions.append(generic)
    return questions


def get_starter_questions(df: pd.DataFrame, data_context: str) -> dict:
    """{"questions", "source" ("llm" or "fallback"), "tokens"}. Never raises."""
    try:
        reply = llm.suggest_questions(data_context)
        questions, tokens = parse_questions(reply["text"]), reply["tokens"]
    except Exception:
        # Failed call (no key, outage, empty reply...): the app must still work.
        questions, tokens = [], (0, 0)
    if len(questions) < MIN_QUESTIONS:
        return {"questions": fallback_questions(df), "source": "fallback", "tokens": tokens}
    return {"questions": questions, "source": "llm", "tokens": tokens}
