import pandas as pd
from agent import pipeline

df = pd.DataFrame({"a": [1, 2, 3]})


def reply(code):
    return {"code": code, "text": None, "tokens": (10, 5)}


def fake_llm(replies):
    calls = []
    def fake(question, context, history=None, failures=None):
        calls.append(list(failures or []))
        return replies[len(calls) - 1]
    return fake, calls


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