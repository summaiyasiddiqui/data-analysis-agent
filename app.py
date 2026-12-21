# app.py - Streamlit UI. Streamlit re-runs this whole file on every interaction,
# so anything that must survive (chat history) lives in st.session_state.
import io
from pathlib import Path

import pandas as pd
import plotly.io as pio
import streamlit as st

from agent.context import build_data_context
from agent.pipeline import answer_question
from agent.llm import LLMError
from agent.starters import get_starter_questions

MAX_MB = 20

# Demo data for visitors without a CSV of their own. Only these two files: never the
# _truth/ copies or the other datasets used for evaluation.
SAMPLE_DIR = Path(__file__).resolve().parent / "sample_data"
SAMPLES = {
    "Sample: sales (clean data)": "sales.csv",
    "Sample: messy orders (messy data)": "messy_orders.csv",
}
UPLOAD = "Upload my own CSV"

VISITOR_NOTE = (
    "New here? The quickest way to try the app is one of the sample datasets. "
    "Please don't upload sensitive or personal files: on the free tier, Google may use "
    "submitted content to improve its products."
)

# One text, shown in both places. Keep it in step with what agent/context.py,
# agent/llm.py and agent/pipeline.py actually send.
PRIVACY_NOTE = (
    "Privacy: this app does not save your file. Only column names and types, a few sample "
    "rows and values, summary statistics, your recent questions and the results of "
    "calculations are sent to Google's Gemini API, never the whole file. "
    "On the free tier, Google may use submitted content to improve its products, "
    "so do not upload sensitive data."
)

st.set_page_config(page_title="Data Analysis Agent", layout="wide")
st.title("Chat with your CSV")
st.caption(PRIVACY_NOTE)


class CSVError(Exception):
    """A problem with the uploaded file whose message is safe to show to the user."""


# Tried in order. pandas already skips a UTF-8 byte-order mark, and latin-1 accepts any
# byte, so latin-1 is the fallback that always decodes (possibly with wrong accented letters).
ENCODINGS = ("utf-8", "utf-8-sig", "latin-1")


@st.cache_data
def load_csv(file_bytes: bytes) -> tuple[pd.DataFrame, str]:
    """Returns (df, encoding used). Cached: re-runs don't re-parse the same file."""
    if b"\x00" in file_bytes:
        # NUL bytes never appear in a plain-text CSV; latin-1 would silently turn a
        # UTF-16 or binary file into garbage columns.
        raise CSVError("This file doesn't look like a plain-text CSV (it may be UTF-16 or a "
                       "binary file). Save it as 'CSV UTF-8' and upload it again.")
    for encoding in ENCODINGS:
        try:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            raise CSVError("This file is empty: no columns were found. "
                           "Please check it and upload another one.")
        except pd.errors.ParserError as e:
            detail = str(e).split("C error:")[-1].strip()
            raise CSVError(f"This file couldn't be read as a CSV ({detail}). Check that every "
                           "row has the same number of columns and that quotes are closed.")
    else:
        raise CSVError("This file's text encoding couldn't be read. Save it as 'CSV UTF-8' "
                       "and upload it again.")
    # Drop rows and columns that are completely empty (common in messy exports).
    return df.dropna(how="all").dropna(axis=1, how="all"), encoding


def build_history(messages: list, max_turns: int = 5) -> list:
    """Pair each user question with the assistant reply that followed it."""
    turns, question = [], None
    for m in messages:
        if m["role"] == "user":
            question = m["text"]
        elif question is not None:
            turns.append({"question": question, "code": m.get("code"),
                          "output": m.get("output") or "", "error": m.get("error"),
                          "text": m.get("text")})
            question = None
    return turns[-max_turns:]  # only the last few turns, to limit token cost


def answer(question: str, df: pd.DataFrame, context: str, history: list) -> dict:
    """One full turn, with automatic retries on code errors."""
    try:
        result = answer_question(question, df, context, history)
    except LLMError as e:
        return {"role": "assistant", "notice": str(e)}
    except Exception:
        return {"role": "assistant",
                "notice": "Something went wrong on our side. Please try again."}
    result["role"] = "assistant"
    return result


def safe_md(text: str) -> str:
    """Escape $ so Streamlit's markdown shows '$1,200 and $500' as money, not as a maths formula."""
    return text.replace("$", r"\$")


def render_assistant(m: dict, key: str):
    if m.get("notice"):
        st.warning(m["notice"])
    if m.get("text"):
        st.markdown(safe_md(m["text"]))
    if m.get("error"):
        st.error("I couldn't get a working answer for that. Try rephrasing, "
                 "or name the columns you mean.")
        with st.expander("Technical details"):
            st.code(m["error"], language=None)
    if m.get("insight"):
        st.markdown(safe_md(m["insight"]))
        if m.get("output"):
            with st.expander("Show raw result"):
                st.code(m["output"], language=None)
    elif m.get("output"):
        st.code(m["output"], language=None)
    if m.get("fig_json"):
        st.plotly_chart(pio.from_json(m["fig_json"]), width="stretch", key=key)
    if m.get("code"):
        with st.expander("Show code"):
            st.code(m["code"], language="python")
    if m.get("attempts", 1) > 1 and not m.get("error"):
        st.caption(f"Fixed automatically after {m['attempts'] - 1} retry(ies).")


def reset_conversation():
    """Switching the data source always starts a new chat with new suggestions."""
    st.session_state.messages = []
    st.session_state.pop("starters", None)


class _FallbackNotCached(Exception):
    """Carries a fallback result out of the cached function below WITHOUT caching it:
    st.cache_data stores nothing when the function raises."""

    def __init__(self, result: dict):
        super().__init__("fallback result, not cached")
        self.result = result


@st.cache_data(show_spinner=False)
def _shared_sample_starters(sample_name: str, data_context: str, _df: pd.DataFrame) -> dict:
    """Starter questions for a built-in sample, shared by every visitor of this server, so
    each sample costs one LLM call per server start instead of one per visitor.
    Only model results are cached; a fallback is retried by the next visitor.
    (_df starts with an underscore, so it is not part of the cache key.)"""
    result = get_starter_questions(_df, data_context)
    if result["source"] != "llm":
        raise _FallbackNotCached(result)
    return result


def starters_for(df: pd.DataFrame, data_context: str, sample_name: str | None) -> dict:
    if sample_name is None:   # an uploaded file: private to this session, never shared
        return get_starter_questions(df, data_context)
    try:
        return _shared_sample_starters(sample_name, data_context, df)
    except _FallbackNotCached as e:
        return e.result


# ---------- data source ----------
# Upload is the default, so no LLM call happens until the visitor picks some data.
st.info(VISITOR_NOTE)
source = st.radio("Data", [UPLOAD, *SAMPLES], horizontal=True, key="source",
                  on_change=reset_conversation)
if source == UPLOAD:
    uploaded = st.file_uploader("Upload a CSV file", type="csv")
    if uploaded is None:
        st.info("Upload a CSV to get started, or pick a sample dataset above.")
        st.stop()
    if uploaded.size > MAX_MB * 1024 * 1024:
        st.error(f"File is too large. The limit is {MAX_MB} MB.")
        st.stop()
    file_name, file_bytes = uploaded.name, uploaded.getvalue()
else:
    file_name = SAMPLES[source]
    file_bytes = (SAMPLE_DIR / file_name).read_bytes()

try:
    df, encoding = load_csv(file_bytes)
except CSVError as e:
    st.error(str(e))
    st.stop()
if df.empty:
    st.error("This file has no data in it (all cells are empty). Please check it and upload another one.")
    st.stop()
if encoding == "latin-1":
    st.caption("This file isn't UTF-8, so it was read as Latin-1. If some accented letters "
               "look wrong, save it as 'CSV UTF-8' and upload it again.")
context = build_data_context(df)

# A new file means a new conversation.
file_key = f"{source}:{file_name}-{len(file_bytes)}"
if st.session_state.get("file_key") != file_key:
    st.session_state.file_key = file_key
    st.session_state.messages = []
    st.session_state.pop("starters", None)

# ---------- preview ----------
c1, c2, c3 = st.columns(3)
c1.metric("Rows", len(df))
c2.metric("Columns", len(df.columns))
c3.metric("Missing values", int(df.isna().sum().sum()))

with st.expander("Preview and column profile"):
    st.dataframe(df.head(10), width="stretch")
    profile = pd.DataFrame({
        "column": df.columns,
        "type": [str(t) for t in df.dtypes],
        "missing": df.isna().sum().values,
    })
    st.dataframe(profile, width="stretch", hide_index=True)

# ---------- starter questions ----------
# One LLM call per uploaded file, never per rerun: the result is kept in session_state
# and tied to file_key, so reruns reuse it and a new file gets new suggestions.
# Built-in samples share one model result across all visitors (see starters_for).
starters = st.session_state.get("starters")
if starters is None or starters["file_key"] != file_key:
    with st.spinner("Suggesting questions..."):
        sample_name = None if source == UPLOAD else file_name
        starters = {"file_key": file_key, **starters_for(df, context, sample_name)}
    st.session_state.starters = starters

# Before the first question: shown openly. After it: tucked into a collapsed expander.
# The buttons keep the same keys in both places, so a click works the same way.
if st.session_state.messages:
    starter_box = st.expander("Suggested questions", expanded=False)
else:
    starter_box = st.container()
    starter_box.caption("Not sure where to start? Try one of these:")
clicked = None
with starter_box:
    for i, starter in enumerate(starters["questions"]):
        # st.button is True only on the rerun right after the click, so a clicked
        # question is answered once, like a typed one.
        if st.button(starter, key=f"starter-{i}"):
            clicked = starter

# ---------- chat ----------
for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.write(m["text"])
        else:
            render_assistant(m, key=f"fig-{i}")

question = st.chat_input("Ask a question about your data") or clicked
if question:  # chat_input returns text only on the run where the user submits
    # Build the history BEFORE adding the new question, so it isn't sent twice.
    history = build_history(st.session_state.messages)

    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            msg = answer(question, df, context, history)
        idx = len(st.session_state.messages)
        render_assistant(msg, key=f"fig-{idx}")
    st.session_state.messages.append(msg)
    st.caption(PRIVACY_NOTE)