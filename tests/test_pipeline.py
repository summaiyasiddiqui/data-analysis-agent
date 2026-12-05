import pandas as pd
import pytest

from agent import pipeline

df = pd.DataFrame({"a": [1, 2, 3]})


# ---------- helpers ----------
def reply(code):
    return {"code": code, "text": None, "tokens": (10, 5)}


def fake_llm(replies):
    """A fake model that returns the given replies one by one and records the failures it was sent."""
    calls = []

    def fake(question, context, history=None, failures=None):
        calls.append(list(failures or []))
        return replies[len(calls) - 1]

    return fake, calls


@pytest.fixture(autouse=True)
def fake_summary(monkeypatch):
    # Runs before every test, so no test ever calls the real summary API.
    monkeypatch.setattr(pipeline, "summarize_result",
                        lambda q, o: {"text": "Summary.", "tokens": (3, 2)})


# ---------- tests ----------
def test_recovers_after_one_failure(monkeypatch):
    fake, calls = fake_llm([reply("print(df['nope'])"), reply("print(df['a'].sum())")])
    monkeypatch.setattr(pipeline, "ask_for_code", fake)
    r = pipeline.answer_question("sum a", df, "ctx", [])
    assert r["error"] is None and "6" in r["output"] and r["attempts"] == 2
    assert "KeyError" in calls[1][0]["error"]   # the error was sent back to the model


def test_gives_up_after_max_retries(monkeypatch):
    fake, calls = fake_llm([reply("print(df['nope'])")] * 3)
    monkeypatch.setattr(pipeline, "ask_for_code", fake)
    r = pipeline.answer_question("sum a", df, "ctx", [])
    assert r["error"] and r["attempts"] == 3


def test_text_reply_skips_execution(monkeypatch):
    fake, _ = fake_llm([{"code": None, "text": "Cannot answer.", "tokens": (1, 1)}])
    monkeypatch.setattr(pipeline, "ask_for_code", fake)
    r = pipeline.answer_question("who?", df, "ctx", [])
    assert r["text"] == "Cannot answer." and r["attempts"] == 1


def test_insight_added(monkeypatch):
    fake, _ = fake_llm([reply("print(df['a'].sum())")])
    monkeypatch.setattr(pipeline, "ask_for_code", fake)
    r = pipeline.answer_question("sum a", df, "ctx", [])
    assert r["insight"] == "Summary." and r["tokens"] == (13, 7)


def test_answer_survives_summary_failure(monkeypatch):
    fake, _ = fake_llm([reply("print(df['a'].sum())")])
    monkeypatch.setattr(pipeline, "ask_for_code", fake)

    def boom(q, o):
        raise RuntimeError("summary down")

    monkeypatch.setattr(pipeline, "summarize_result", boom)
    r = pipeline.answer_question("sum a", df, "ctx", [])
    assert r["error"] is None and r["insight"] is None and "6" in r["output"]