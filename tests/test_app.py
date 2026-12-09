# UI regression tests for render_assistant, using Streamlit's AppTest.
# The pipeline is faked: no API calls, no real key needed.
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
CSV = ("sample.csv", b"a,b\n1,x\n2,y\n3,x\n", "text/csv")


def fake_result(insight, fig_json=None):
    return {"code": "print(df['a'].sum())", "text": None, "insight": insight,
            "output": "RAW-OUTPUT 6", "fig_json": fig_json, "error": None,
            "attempts": 1, "tokens": (0, 0)}


@pytest.fixture
def ask(monkeypatch):
    """Upload a CSV, ask one question, and return the app after it answers."""
    def run(insight, fig_json=None):
        monkeypatch.setattr("agent.pipeline.answer_question",
                            lambda question, df, context, history: fake_result(insight, fig_json))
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


# ---------- loading bad files ----------
def upload(data: bytes, name="data.csv"):
    """Upload a file and return the app after it has processed it."""
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.file_uploader[0].set_value((name, data, "text/csv")).run()
    assert not at.exception   # never a raw traceback
    return at


def errors_shown(at):
    return " ".join(e.value for e in at.error)


def test_non_utf8_csv_is_read_as_latin1():
    at = upload(b"name,city\nJos\xe9,M\xfcnchen\n")
    assert errors_shown(at) == ""
    assert at.metric[0].value == "1"                      # Rows
    assert at.dataframe[0].value["name"].tolist() == ["José"]
    assert any("Latin-1" in c.value for c in at.caption)


def test_utf8_csv_has_no_encoding_note():
    at = upload("name\nJosé\n".encode("utf-8"))
    assert errors_shown(at) == ""
    assert not any("Latin-1" in c.value for c in at.caption)


def test_broken_csv_shows_plain_message():
    at = upload(b"a,b\n1,2\n3,4,5,6\n")
    msg = errors_shown(at)
    assert "couldn't be read as a CSV" in msg and "line 3" in msg


def test_empty_file_shows_plain_message():
    assert "no columns were found" in errors_shown(upload(b""))


def test_utf16_file_is_rejected_not_garbled():
    assert "plain-text CSV" in errors_shown(upload("a,b\n1,2\n".encode("utf-16")))


# ---------- privacy note ----------
def test_privacy_note_is_the_same_in_both_places(ask):
    at = ask("ok")   # after a question the note is shown at the top and under the answer
    notes = [c.value for c in at.caption if c.value.startswith("Privacy:")]
    assert len(notes) == 2 and notes[0] == notes[1]
    assert "Gemini API" in notes[0] and "sensitive data" in notes[0]


# ---------- chart ----------
def test_chart_is_rendered(ask):
    import plotly.express as px
    fig_json = px.bar(x=["a", "b"], y=[1, 2]).to_json()
    at = ask("A chart.", fig_json)
    assert len(at.get("plotly_chart")) == 1
