# Tests for agent/starters.py and llm.suggest_questions. The LLM is always faked.
import json

import pandas as pd
import pytest
from google.genai import errors, types

from agent import llm, starters

SALES = pd.read_csv("sample_data/sales.csv")


# ---------- parse_questions ----------
def test_parses_good_json():
    qs = ["What is the total revenue?", "What is the total revenue by region?",
          "Show a chart of revenue over date."]
    assert starters.parse_questions(json.dumps(qs)) == qs


@pytest.mark.parametrize("text", ["not json", "{'a': 1}", '{"questions": ["x?"]}', "42", "", None])
def test_bad_json_gives_nothing(text):
    assert starters.parse_questions(text) == []


def test_empty_list_gives_nothing():
    assert starters.parse_questions("[]") == []


def test_drops_anything_that_is_not_a_short_string():
    text = json.dumps(["Total revenue?", 7, None, ["nested?"], {"q": "x"}, "", "hi",
                       "x" * 121, "Total revenue?", "  Average   units\nper order? "])
    assert starters.parse_questions(text) == ["Total revenue?", "Average units per order?"]


def test_tolerates_code_fence_and_caps_at_five():
    text = "```json\n" + json.dumps([f"Question number {i}?" for i in range(8)]) + "\n```"
    assert len(starters.parse_questions(text)) == 5


# ---------- fallback_questions ----------
def test_fallback_uses_real_columns_and_skips_ids():
    qs = starters.fallback_questions(SALES)
    assert len(qs) == 3
    assert qs == ["What is the total of units?",            # order_id is skipped
                  "What is the total of units for each region?",
                  "Which columns have missing values, and how many?"]


def test_fallback_without_numeric_columns():
    df = pd.DataFrame({"city": ["A", "B", "A"]})
    assert starters.fallback_questions(df)[0] == "How many rows are there for each city?"
    assert len(starters.fallback_questions(df)) == 3


# ---------- get_starter_questions: never raises ----------
def fake_suggest(text, tokens=(300, 40)):
    return lambda context: {"text": text, "tokens": tokens}


def test_good_reply_is_used(monkeypatch):
    qs = ["What is the total revenue?", "Revenue by region?", "Chart revenue by month."]
    monkeypatch.setattr(llm, "suggest_questions", fake_suggest(json.dumps(qs)))
    r = starters.get_starter_questions(SALES, "ctx")
    assert r == {"questions": qs, "source": "llm", "tokens": (300, 40)}


@pytest.mark.parametrize("text", ["not json", "[]", json.dumps(["Only one question?"])])
def test_bad_or_short_reply_falls_back(monkeypatch, text):
    monkeypatch.setattr(llm, "suggest_questions", fake_suggest(text))
    r = starters.get_starter_questions(SALES, "ctx")
    assert r["source"] == "fallback" and len(r["questions"]) == 3


@pytest.mark.parametrize("error", [llm.LLMError("busy"), llm.EmptyReplyError("empty"),
                                   RuntimeError("unexpected")])
def test_failing_call_falls_back_without_raising(monkeypatch, error):
    def boom(context):
        raise error
    monkeypatch.setattr(llm, "suggest_questions", boom)
    r = starters.get_starter_questions(SALES, "ctx")
    assert r["source"] == "fallback" and r["tokens"] == (0, 0)


def test_no_api_key_falls_back():
    # conftest removes every key, so the real llm.suggest_questions fails at get_client().
    assert starters.get_starter_questions(SALES, "ctx")["source"] == "fallback"


# ---------- llm.suggest_questions with a fake Gemini client ----------
class CapturingModels:
    def __init__(self, outcome):
        self.outcome, self.calls = outcome, []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def install(monkeypatch, outcome):
    client = type("FakeClient", (), {})()
    client.models = CapturingModels(outcome)
    monkeypatch.setattr(llm, "_client", client)
    return client.models


def test_suggest_questions_asks_for_json(monkeypatch):
    reply = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(
            role="model", parts=[types.Part(text='["What is the total revenue?"]')]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=300, candidates_token_count=40))
    models = install(monkeypatch, reply)
    r = llm.suggest_questions("Columns: revenue")
    assert r == {"text": '["What is the total revenue?"]', "tokens": (300, 40)}
    sent = models.calls[0]
    assert sent["config"].response_mime_type == "application/json"
    assert sent["contents"].startswith(llm.STARTER_QUESTIONS_PROMPT)
    assert sent["contents"].endswith("Columns: revenue")


def test_suggest_questions_tries_only_once(monkeypatch):
    waits = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    models = install(monkeypatch, errors.ServerError(
        503, {"error": {"code": 503, "message": "x", "status": "UNAVAILABLE"}}))
    with pytest.raises(llm.LLMError):
        llm.suggest_questions("ctx")
    assert len(models.calls) == 1 and waits == []   # no 2s/4s/8s waits on upload
