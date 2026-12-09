# UI regression tests for render_assistant, using Streamlit's AppTest.
# The pipeline is faked: no API calls, no real key needed.
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
CSV = ("sample.csv", b"a,b\n1,x\n2,y\n3,x\n", "text/csv")


def fake_result(insight):
    return {"code": "print(df['a'].sum())", "text": None, "insight": insight,
            "output": "RAW-OUTPUT 6", "fig_json": None, "error": None,
            "attempts": 1, "tokens": (0, 0)}


@pytest.fixture
def ask(monkeypatch):
    """Upload a CSV, ask one question, and return the app after it answers."""
    # agent/llm.py creates the Gemini client at import time, and the client refuses to
    # start without a key. This fake key is never used: answer_question is replaced below.
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")

    def run(insight):
        monkeypatch.setattr("agent.pipeline.answer_question",
                            lambda question, df, context, history: fake_result(insight))
        at = AppTest.from_file(APP, default_timeout=30)
        at.run()
        at.file_uploader[0].set_value(CSV).run()
        at.chat_input[0].set_value("What is the total of a?").run()
        assert not at.exception
        return at

    return run


def raw_result_expanders(at):
    return [e for e in at.expander if e.label == "Show raw result"]


def test_insight_shown_with_raw_result_in_expander(ask):
    at = ask("The total is $1,200 and $500 was refunded.")
    # The insight is shown, with $ escaped so markdown doesn't render it as maths.
    assert any(r"\$1,200 and \$500" in m.value for m in at.markdown)
    # The raw output is reachable inside the "Show raw result" expander.
    [exp] = raw_result_expanders(at)
    assert any("RAW-OUTPUT 6" in c.value for c in exp.code)


def test_raw_output_shown_directly_when_no_insight(ask):
    at = ask(None)
    assert raw_result_expanders(at) == []
    assert any("RAW-OUTPUT 6" in c.value for c in at.code)
