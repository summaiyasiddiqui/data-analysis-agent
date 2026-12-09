# Tests for how eval/run_eval.py scores LLM errors. answer_question is faked: no API calls.
import pytest

from agent.llm import EmptyReplyError, LLMError
from eval import run_eval

Q = {"id": "t1", "dataset": "sales.csv", "category": "aggregate", "kind": "number",
     "split": "dev", "question": "What is the total revenue?", "truth": "df['revenue'].sum()"}


def raises(error):
    def fake(*args, **kwargs):
        raise error
    return fake


def answers(output):
    def fake(*args, **kwargs):
        return {"code": "print(1)", "text": None, "insight": None, "output": output,
                "fig_json": None, "error": None, "attempts": 1, "tokens": (10, 5)}
    return fake


def test_empty_reply_counts_as_failed(monkeypatch):
    monkeypatch.setattr(run_eval, "answer_question", raises(EmptyReplyError("empty answer")))
    rec = run_eval.run_question(Q)
    assert rec["status"] == "empty_reply" and rec["correct"] is False


def test_empty_reply_on_manual_question_is_not_scored(monkeypatch):
    monkeypatch.setattr(run_eval, "answer_question", raises(EmptyReplyError("empty answer")))
    rec = run_eval.run_question({**Q, "kind": "manual"})
    assert rec["status"] == "empty_reply" and rec["correct"] is None


@pytest.mark.parametrize("message", ["Could not reach the AI service.",
                                     "No Gemini API key is set."])
def test_other_llm_errors_are_excluded(monkeypatch, message):
    monkeypatch.setattr(run_eval, "answer_question", raises(LLMError(message)))
    rec = run_eval.run_question(Q)
    assert rec["status"] == "llm_error" and rec["correct"] is None


def test_summary_counts_each_case(monkeypatch):
    truth = run_eval.ground_truth(Q)
    records = []
    for fake in (answers(f"ANSWER: {truth}"), raises(EmptyReplyError("empty")),
                 raises(LLMError("Could not reach the AI service."))):
        monkeypatch.setattr(run_eval, "answer_question", fake)
        records.append(run_eval.run_question(Q))

    s = run_eval.summarize(records)
    assert s["scored_automatically"] == 2          # the right answer + the empty reply
    assert s["accuracy_pct"] == 50.0               # the empty reply is a failure
    assert s["empty_replies_counted_as_failed"] == 1
    assert s["llm_errors_excluded"] == 1           # the outage is not in the denominator


def test_eval_never_asks_for_starter_questions(monkeypatch):
    # Run the REAL pipeline with only its two LLM calls faked; a starter-question call fails.
    from agent import llm, pipeline
    monkeypatch.setattr(llm, "suggest_questions", raises(AssertionError("called during eval")))
    monkeypatch.setattr(pipeline, "ask_for_code", lambda *a, **k: {
        "code": "print(df['revenue'].sum())", "text": None, "tokens": (1, 1)})
    monkeypatch.setattr(pipeline, "summarize_result", lambda q, o: {"text": "ok", "tokens": (1, 1)})
    assert run_eval.run_question(Q)["status"] == "ok"
