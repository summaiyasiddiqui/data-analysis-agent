# UI regression tests for render_assistant, using Streamlit's AppTest.
# The pipeline is faked: no API calls, no real key needed.
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
CSV = ("sample.csv", b"a,b\n1,x\n2,y\n3,x\n", "text/csv")

_real_from_file = AppTest.from_file


@pytest.fixture(autouse=True)
def isolated_secrets(monkeypatch):
    """Every AppTest gets its own non-empty secrets dict. AppTest then never reads a
    secrets.toml on this machine, so a real ACCESS_CODE or limit can't leak into tests."""
    def from_file(*args, **kwargs):
        at = _real_from_file(*args, **kwargs)
        at.secrets["TEST_ONLY_ISOLATION"] = "1"
        return at
    monkeypatch.setattr(AppTest, "from_file", staticmethod(from_file))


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


# ---------- starter questions (Plan Step 4) ----------
import json  # noqa: E402

STARTERS = ["What is the total of a?", "How many rows are there for each b?",
            "Show a chart of a by b."]


def starter_buttons(at):
    return [b for b in at.button if (b.key or "").startswith("starter-")]


@pytest.fixture
def starter_app(monkeypatch):
    """App after a CSV upload, with the suggestion call and the pipeline faked."""
    calls, asked = [], []

    def fake_suggest(context):
        calls.append(context)
        return {"text": json.dumps(STARTERS), "tokens": (300, 40)}

    def fake_answer(question, df, context, history):
        asked.append(question)
        return fake_result("Answer.")

    monkeypatch.setattr("agent.llm.suggest_questions", fake_suggest)
    monkeypatch.setattr("agent.pipeline.answer_question", fake_answer)
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.file_uploader[0].set_value(CSV).run()
    assert not at.exception
    return at, calls, asked


def test_suggestions_shown_as_buttons(starter_app):
    at, calls, _ = starter_app
    assert [b.label for b in starter_buttons(at)] == STARTERS
    assert len(calls) == 1


def test_suggestion_call_is_made_once_per_file(starter_app):
    at, calls, _ = starter_app
    at.run()
    at.run()
    at.chat_input[0].set_value("A typed question").run()
    starter_buttons(at)[1].click().run()
    assert len(calls) == 1      # reruns, a typed question and a click reuse the cached result


def test_clicking_a_suggestion_adds_one_chat_turn(starter_app):
    at, _, asked = starter_app
    starter_buttons(at)[0].click().run()
    assert asked == [STARTERS[0]]                          # same pipeline as typing
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert at.chat_message[0].markdown[0].value == STARTERS[0]
    at.run()
    assert asked == [STARTERS[0]]                          # not run again on a rerun
    assert len(at.chat_message) == 2


def test_new_file_gets_new_suggestions(starter_app):
    at, calls, _ = starter_app
    at.file_uploader[0].set_value(("other.csv", b"x,y\n1,2\n3,4\n", "text/csv")).run()
    assert len(calls) == 2


def test_failed_suggestion_call_shows_fallback_without_error(monkeypatch):
    def boom(context):
        raise RuntimeError("service down")
    monkeypatch.setattr("agent.llm.suggest_questions", boom)
    at = upload(CSV[1])
    assert len(starter_buttons(at)) == 3                   # generic questions from column names
    assert errors_shown(at) == "" and len(at.warning) == 0


def suggestion_expanders(at):
    return [e for e in at.expander if e.label == "Suggested questions"]


def test_suggestions_move_into_collapsed_expander_after_first_question(starter_app):
    at, _, asked = starter_app
    assert suggestion_expanders(at) == []                  # shown openly before any question
    starter_buttons(at)[0].click().run()
    at.run()                                               # the next normal rerun
    [box] = suggestion_expanders(at)
    assert box.proto.expanded is False                     # collapsed
    assert [b.label for b in box.button] == STARTERS       # the buttons live inside it
    box.button[2].click().run()                            # and still work from there
    assert asked == [STARTERS[0], STARTERS[2]]
    assert len(at.chat_message) == 4


# ---------- sample dataset picker (Plan Step 5) ----------
import pandas as pd  # noqa: E402

SALES = "Sample: sales (clean data)"
MESSY = "Sample: messy orders (messy data)"


def expected_rows(name):
    return str(len(pd.read_csv(f"sample_data/{name}").dropna(how="all")))


@pytest.fixture
def picker_app(monkeypatch):
    """App with the suggestion call and the pipeline faked, before any data is chosen."""
    calls, asked = [], []
    monkeypatch.setattr("agent.llm.suggest_questions",
                        lambda context: calls.append(context) or {"text": json.dumps(STARTERS),
                                                                 "tokens": (1, 1)})
    monkeypatch.setattr("agent.pipeline.answer_question",
                        lambda question, df, context, history: asked.append(question)
                        or fake_result("Answer."))
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    return at, calls, asked


def test_picker_offers_only_upload_and_two_demo_files(picker_app):
    at, calls, _ = picker_app
    assert at.radio(key="source").options == ["Upload my own CSV", SALES, MESSY]
    assert at.radio(key="source").value == "Upload my own CSV"   # default
    assert calls == []                                           # no LLM call before data is chosen


def test_picker_never_lists_eval_truth_or_fresh_files():
    import ast
    tree = ast.parse(open(APP, encoding="utf-8").read())
    samples = next(n.value for n in tree.body
                   if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SAMPLES")
    assert sorted(v.value for v in samples.values) == ["messy_orders.csv", "sales.csv"]


@pytest.mark.parametrize("label, name", [(SALES, "sales.csv"), (MESSY, "messy_orders.csv")])
def test_sample_dataset_loads(picker_app, label, name):
    at, calls, _ = picker_app
    at.radio(key="source").set_value(label).run()
    assert not at.exception and errors_shown(at) == ""
    assert len(at.file_uploader) == 0                            # no uploader for a sample
    assert at.metric[0].value == expected_rows(name)             # Rows
    assert len(calls) == 1 and len(starter_buttons(at)) == 3


def test_switching_source_resets_chat_and_suggestions(picker_app):
    at, calls, asked = picker_app
    at.radio(key="source").set_value(SALES).run()
    at.chat_input[0].set_value("Total revenue?").run()
    assert len(at.chat_message) == 2 and len(calls) == 1

    at.radio(key="source").set_value(MESSY).run()
    assert len(at.chat_message) == 0                             # new chat
    assert len(calls) == 2                                       # new suggestions

    at.radio(key="source").set_value(SALES).run()                # back again: still a fresh chat
    assert len(at.chat_message) == 0
    assert len(calls) == 2                                       # sales suggestions come from the shared cache
    assert asked == ["Total revenue?"]                           # nothing re-run on switching


def test_switching_from_upload_to_sample_resets_chat(picker_app):
    at, _, _ = picker_app
    at.file_uploader[0].set_value(CSV).run()
    at.chat_input[0].set_value("A question").run()
    assert len(at.chat_message) == 2
    at.radio(key="source").set_value(SALES).run()
    assert len(at.chat_message) == 0


# ---------- visitor note ----------
def test_visitor_note_shown_before_any_data_is_chosen():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    note = " ".join(i.value for i in at.info)
    assert "sample datasets" in note and "sensitive" in note and "improve its products" in note


# ---------- shared starter suggestions for the built-in samples ----------
import streamlit as st  # noqa: E402


@pytest.fixture(autouse=True)
def clear_shared_caches():
    """Caches are shared by the whole test process (the daily counter is a cache_resource):
    start every test empty."""
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def new_visitor():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    return at


def test_sample_suggestions_are_shared_across_visitors(monkeypatch):
    calls = []
    monkeypatch.setattr("agent.llm.suggest_questions",
                        lambda c: calls.append(c) or {"text": json.dumps(STARTERS), "tokens": (1, 1)})
    for _ in range(3):                                  # three separate sessions
        at = new_visitor()
        at.radio(key="source").set_value(SALES).run()
        assert [b.label for b in starter_buttons(at)] == STARTERS
    assert len(calls) == 1                              # one model call for all of them


def test_fallback_suggestions_are_never_shared(monkeypatch):
    mode, calls = ["fail"], []

    def suggest(context):
        calls.append(context)
        if mode[0] == "fail":
            raise RuntimeError("service down")
        return {"text": json.dumps(STARTERS), "tokens": (1, 1)}

    monkeypatch.setattr("agent.llm.suggest_questions", suggest)
    first = new_visitor()
    first.radio(key="source").set_value(SALES).run()
    assert [b.label for b in starter_buttons(first)] != STARTERS      # generic fallback shown

    mode[0] = "ok"
    second = new_visitor()
    second.radio(key="source").set_value(SALES).run()
    assert len(calls) == 2                                            # fallback was not cached: tried again
    assert [b.label for b in starter_buttons(second)] == STARTERS

    third = new_visitor()
    third.radio(key="source").set_value(SALES).run()
    assert len(calls) == 2                                            # the model result IS cached


def test_uploaded_files_are_never_shared(monkeypatch):
    calls = []
    monkeypatch.setattr("agent.llm.suggest_questions",
                        lambda c: calls.append(c) or {"text": json.dumps(STARTERS), "tokens": (1, 1)})
    for _ in range(2):                                  # two visitors upload the same file
        at = new_visitor()
        at.file_uploader[0].set_value(CSV).run()
    assert len(calls) == 2                              # each upload gets its own call


# ---------- Step 6: limits and access code ----------
import datetime as dt  # noqa: E402

from agent.llm import LLMError  # noqa: E402

SECRET_CODE = "correct-horse-42"


def limited_app(monkeypatch, result=None, suggest_fails=False, **secrets):
    """Upload CSV with the given secrets; the pipeline and starter call are faked and counted."""
    asked, suggested = [], []

    def suggest(context):
        suggested.append(context)
        if suggest_fails:
            raise RuntimeError("down")
        return {"text": json.dumps(STARTERS), "tokens": (1, 1)}

    monkeypatch.setattr("agent.llm.suggest_questions", suggest)
    monkeypatch.setattr("agent.pipeline.answer_question",
                        lambda q, df, c, h: asked.append(q) or dict(result or fake_result(None)))
    at = AppTest.from_file(APP, default_timeout=30)
    at.secrets.update(secrets)
    at.run()
    return at, asked, suggested


def ask_q(at, text="Q?"):
    at.chat_input[0].set_value(text).run()
    assert not at.exception


def page_text(at):
    return " ".join(e.value for kind in ("info", "warning", "error") for e in getattr(at, kind))


# --- access code ---

def test_no_access_code_means_no_gate(monkeypatch):
    at, _, _ = limited_app(monkeypatch)
    assert len(at.text_input) == 0 and len(at.radio) == 1      # straight to the app


def test_empty_access_code_means_no_gate(monkeypatch):
    at, _, _ = limited_app(monkeypatch, ACCESS_CODE="")
    assert len(at.text_input) == 0 and len(at.radio) == 1


def test_access_code_gate_blocks_until_correct(monkeypatch):
    at, _, suggested = limited_app(monkeypatch, ACCESS_CODE=SECRET_CODE)
    assert len(at.radio) == 0 and at.text_input[0].label == "Access code"
    at.text_input[0].input("wrong").run()
    assert len(at.radio) == 0 and "isn't right. 4 attempt(s) left" in page_text(at)
    at.text_input[0].input(SECRET_CODE).run()
    assert not at.exception and len(at.text_input) == 0 and len(at.radio) == 1
    assert suggested == []                                     # nothing sent before the gate opened


def test_access_code_never_appears_on_the_page(monkeypatch):
    at, _, _ = limited_app(monkeypatch, ACCESS_CODE=SECRET_CODE)
    at.text_input[0].input("wrong").run()
    at.text_input[0].input(SECRET_CODE).run()
    at.file_uploader[0].set_value(CSV).run()
    ask_q(at)
    shown = [str(e.value) for kind in ("title", "markdown", "caption", "info", "warning",
                                       "error", "code", "text") for e in getattr(at, kind)]
    assert not any(SECRET_CODE in v for v in shown)
    state = at.session_state                                   # typed code not kept
    assert "access_code_input" not in state or state["access_code_input"] == ""


def test_app_source_never_prints_or_logs_secrets():
    import ast
    tree = ast.parse(open(APP, encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "print":
            raise AssertionError("print() in app.py")
        if isinstance(node, ast.Attribute) and node.attr in {"debug", "info", "warning", "error",
                                                              "exception", "critical"}:
            assert getattr(node.value, "id", "") == "st", "logging call in app.py"
    for name in ("ACCESS_CODE", "entered"):     # the code is only ever compared, never shown
        uses = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and getattr(n.func, "attr", "") in {"write", "markdown", "error", "info", "warning",
                                                    "caption", "code", "text"}
                and any(isinstance(x, ast.Name) and x.id == name for a in n.args for x in ast.walk(a))]
        assert uses == [], name


def test_wrong_access_codes_are_limited_per_session(monkeypatch):
    at, _, suggested = limited_app(monkeypatch, ACCESS_CODE=SECRET_CODE)
    for i in range(5):
        at.text_input[0].input(f"wrong-{i}").run()
    assert len(at.text_input) == 0 and "Too many wrong" in page_text(at)
    at.run()
    assert len(at.text_input) == 0 and len(at.radio) == 0      # still locked on rerun
    assert suggested == []


def test_same_wrong_code_twice_counts_twice(monkeypatch):
    at, _, _ = limited_app(monkeypatch, ACCESS_CODE=SECRET_CODE)
    at.text_input[0].input("wrong").run()
    at.text_input[0].input("wrong").run()
    assert "3 attempt(s) left" in page_text(at)
    at.run()                                                   # a plain rerun is not an attempt
    assert "3 attempt(s) left" in page_text(at)


def test_fourth_try_can_still_succeed(monkeypatch):
    at, _, _ = limited_app(monkeypatch, ACCESS_CODE=SECRET_CODE)
    for i in range(4):
        at.text_input[0].input(f"wrong-{i}").run()
    at.text_input[0].input(SECRET_CODE).run()
    assert not at.exception and len(at.radio) == 1


# --- per-session limit ---

def test_session_limit_stops_questions(monkeypatch):
    at, asked, _ = limited_app(monkeypatch, SESSION_LIMIT=2)
    at.file_uploader[0].set_value(CSV).run()
    ask_q(at, "one"); ask_q(at, "two")
    assert asked == ["one", "two"]
    assert at.chat_input[0].disabled and "limit for one visit" in page_text(at)


def test_session_limit_survives_switching_data(monkeypatch):
    at, asked, _ = limited_app(monkeypatch, SESSION_LIMIT=1)
    at.file_uploader[0].set_value(CSV).run()
    ask_q(at, "one")
    at.radio(key="source").set_value(SALES).run()
    assert at.chat_input[0].disabled                           # a new file is not a new allowance


def test_session_limit_ignores_data_loads(monkeypatch):
    at, asked, suggested = limited_app(monkeypatch, SESSION_LIMIT=1)
    at.file_uploader[0].set_value(CSV).run()
    at.radio(key="source").set_value(SALES).run()
    at.radio(key="source").set_value(MESSY).run()
    assert len(suggested) == 3 and not at.chat_input[0].disabled
    ask_q(at, "one")
    assert asked == ["one"]


# --- daily limit ---

def test_question_counts_attempts_plus_insight(monkeypatch):
    # 8 requests a day. Starter call = 1; each question = 2 attempts + 1 insight = 3.
    res = dict(fake_result("An insight"), attempts=2)
    at, asked, _ = limited_app(monkeypatch, result=res, DAILY_LIMIT=8)
    at.file_uploader[0].set_value(CSV).run()                   # 1 -> 7 left
    ask_q(at, "one")                                           # 3 -> 4 left
    ask_q(at, "two")                                           # 4 left: allowed -> 1 left
    ask_q(at, "three")                                         # refused
    assert asked == ["one", "two"] and "midnight UTC" in page_text(at)


def test_question_without_insight_counts_attempts_only(monkeypatch):
    at, asked, _ = limited_app(monkeypatch, result=fake_result(None), DAILY_LIMIT=6)
    at.file_uploader[0].set_value(CSV).run()                   # 1 -> 5 left
    ask_q(at, "one")                                           # 1 -> 4 left
    ask_q(at, "two")                                           # 4 left: allowed
    assert asked == ["one", "two"]


def test_refused_question_does_not_use_session_allowance(monkeypatch):
    at, asked, _ = limited_app(monkeypatch, DAILY_LIMIT=4, SESSION_LIMIT=1)
    at.file_uploader[0].set_value(CSV).run()                   # 3 left: below headroom
    ask_q(at, "one")
    assert asked == [] and not at.chat_input[0].disabled
    assert len(at.chat_message) == 0


def test_llm_error_counts_the_full_four(monkeypatch):
    def broken(q, df, c, h):
        raise LLMError("The free usage limit was reached. Please wait a minute and try again.")

    at, _, _ = limited_app(monkeypatch, DAILY_LIMIT=9)
    monkeypatch.setattr("agent.pipeline.answer_question", broken)
    at.file_uploader[0].set_value(CSV).run()                   # 1 -> 8
    ask_q(at, "one")                                           # error: 4 -> 4
    assert "free usage limit" in page_text(at)
    calls = []
    monkeypatch.setattr("agent.pipeline.answer_question",
                        lambda q, df, c, h: calls.append(q) or fake_result(None))
    ask_q(at, "two")                                           # 4 left: allowed, 1 used -> 3
    ask_q(at, "three")                                         # refused
    assert calls == ["two"]


def _daily_counter_class():
    """_DailyCounter from app.py on its own (importing app.py would run the whole page)."""
    import ast
    import threading
    src = open(APP, encoding="utf-8").read()
    node = next(n for n in ast.parse(src).body
                if isinstance(n, ast.ClassDef) and n.name == "_DailyCounter")
    ns = {"threading": threading}
    exec(ast.get_source_segment(src, node), ns)
    return ns["_DailyCounter"]


def test_two_visitors_at_the_same_moment_cannot_both_reserve():
    import threading
    Counter = _daily_counter_class()
    for _ in range(200):                                       # many rounds to give a race a chance
        counter = Counter(4)                                   # room for exactly one question
        start, results = threading.Barrier(2), []

        def visitor():
            start.wait()                                       # both ask at the same moment
            results.append(counter.try_reserve(4))

        threads = [threading.Thread(target=visitor) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sorted(results) == [False, True]


def test_reserve_waits_for_the_lock():
    import threading
    counter = _daily_counter_class()(4)
    done = threading.Event()
    with counter._lock:                                        # another visitor is mid-update
        t = threading.Thread(target=lambda: (counter.try_reserve(4), done.set()))
        t.start()
        assert not done.wait(0.3)                              # blocked: check and take are locked
    t.join(5)
    assert done.is_set() and counter.try_reserve(1) is False   # it took all 4


def test_release_hands_back_unused_requests():
    counter = _daily_counter_class()(4)
    assert counter.try_reserve(4) and not counter.try_reserve(1)
    counter.release(3)
    assert counter.try_reserve(3) and not counter.try_reserve(1)


def test_cached_sample_load_costs_nothing(monkeypatch):
    at, _, suggested = limited_app(monkeypatch, DAILY_LIMIT=5)
    at.radio(key="source").set_value(SALES).run()              # model call: 1 -> 4 left
    second, asked, _ = limited_app(monkeypatch, DAILY_LIMIT=5)
    second.radio(key="source").set_value(SALES).run()          # cached: still 4 left
    ask_q(second, "one")
    assert len(suggested) == 1 and asked == ["one"]


def test_no_daily_requests_left_uses_generic_suggestions(monkeypatch):
    at, _, suggested = limited_app(monkeypatch, DAILY_LIMIT=0)
    at.file_uploader[0].set_value(CSV).run()
    assert suggested == []                                     # model not called
    assert len(starter_buttons(at)) >= 3 and not at.exception


def test_failed_starter_call_still_counts(monkeypatch):
    at, asked, suggested = limited_app(monkeypatch, suggest_fails=True, DAILY_LIMIT=4)
    at.file_uploader[0].set_value(CSV).run()                   # sent, failed: 1 -> 3 left
    ask_q(at, "one")
    assert len(suggested) == 1 and asked == []


def test_daily_limit_is_shared_by_all_visitors(monkeypatch):
    a, asked_a, _ = limited_app(monkeypatch, DAILY_LIMIT=6)
    a.file_uploader[0].set_value(CSV).run()                    # 1 -> 5
    ask_q(a, "a1")                                             # 1 -> 4
    b, asked_b, _ = limited_app(monkeypatch, DAILY_LIMIT=6)
    b.file_uploader[0].set_value(CSV).run()                    # 1 -> 3: below headroom
    ask_q(b, "b1")
    assert asked_b == [] and "midnight UTC" in page_text(b)


def test_daily_count_resets_at_utc_midnight(monkeypatch):
    real = dt.datetime

    class FakeNow(real):
        current = real(2026, 12, 21, 23, 59, tzinfo=dt.timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz) if tz else cls.current.replace(tzinfo=None)

    monkeypatch.setattr(dt, "datetime", FakeNow)
    at, asked, _ = limited_app(monkeypatch, DAILY_LIMIT=5)
    at.file_uploader[0].set_value(CSV).run()                   # 1 -> 4
    ask_q(at, "before")                                        # 1 -> 3: below headroom
    ask_q(at, "refused")
    FakeNow.current = real(2026, 12, 22, 0, 0, tzinfo=dt.timezone.utc)
    ask_q(at, "after midnight")
    assert asked == ["before", "after midnight"]


def test_bad_limit_values_fall_back_to_defaults(monkeypatch):
    at, asked, _ = limited_app(monkeypatch, DAILY_LIMIT="lots", SESSION_LIMIT=-3)
    at.file_uploader[0].set_value(CSV).run()
    ask_q(at, "one")
    assert asked == ["one"] and not at.exception


def test_limits_are_not_in_the_agent_or_eval():
    root = Path(APP).parent
    for f in [*root.glob("agent/*.py"), *root.glob("eval/*.py")]:
        text = f.read_text(encoding="utf-8")
        for word in ("DAILY_LIMIT", "SESSION_LIMIT", "ACCESS_CODE", "st.secrets"):
            assert word not in text, f"{word} in {f.name}"
