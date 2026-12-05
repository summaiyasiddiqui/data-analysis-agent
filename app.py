# app.py - Streamlit UI. Streamlit re-runs this whole file on every interaction,
# so anything that must survive (chat history) lives in st.session_state.
import io

import pandas as pd
import plotly.io as pio
import streamlit as st

from agent.context import build_data_context
from agent.executor import run_code
from agent.llm import ask_for_code

MAX_MB = 20

st.set_page_config(page_title="Data Analysis Agent", layout="wide")
st.title("Chat with your CSV")
st.caption(
    "Privacy: your data is processed in this session and not stored. "
    "Only column names, types, sample rows and summary statistics are sent to the AI model."
)


@st.cache_data
def load_csv(file_bytes: bytes) -> pd.DataFrame:
    # Cached: re-runs don't re-parse the same file.
    df = pd.read_csv(io.BytesIO(file_bytes))
    # Drop rows and columns that are completely empty (common in messy exports).
    return df.dropna(how="all").dropna(axis=1, how="all")


def answer(question: str, df: pd.DataFrame, context: str) -> dict:
    """One full turn: LLM writes code -> sandbox runs it -> package the result."""
    try:
        reply = ask_for_code(question, context)
    except Exception:
        return {"role": "assistant",
                "error": "The AI service is busy or unavailable. Please try again in a moment."}

    if reply["code"] is None:  # the model declined to write code
        return {"role": "assistant", "text": reply["text"]}

    result = run_code(df, reply["code"])
    return {
        "role": "assistant",
        "code": reply["code"],
        "output": result["output"],
        "fig_json": result["fig_json"],
        "error": None if result["ok"] else result["error"],
    }


def render_assistant(m: dict, key: str):
    if m.get("text"):
        st.write(m["text"])
    if m.get("error"):
        st.error(f"Sorry, I couldn't answer that. {m['error']}")
    if m.get("output"):
        st.code(m["output"], language=None)
    if m.get("fig_json"):
        st.plotly_chart(pio.from_json(m["fig_json"]), use_container_width=True, key=key)
    if m.get("code"):
        with st.expander("Show code"):
            st.code(m["code"], language="python")


# ---------- upload ----------
uploaded = st.file_uploader("Upload a CSV file", type="csv")
if uploaded is None:
    st.info("Upload a CSV to get started.")
    st.stop()

if uploaded.size > MAX_MB * 1024 * 1024:
    st.error(f"File is too large. The limit is {MAX_MB} MB.")
    st.stop()

df = load_csv(uploaded.getvalue())
if df.empty:
    st.error("This file has no data in it (all cells are empty). Please check it and upload another one.")
    st.stop()
context = build_data_context(df)

# A new file means a new conversation.
file_key = f"{uploaded.name}-{uploaded.size}"
if st.session_state.get("file_key") != file_key:
    st.session_state.file_key = file_key
    st.session_state.messages = []

# ---------- preview ----------
c1, c2, c3 = st.columns(3)
c1.metric("Rows", len(df))
c2.metric("Columns", len(df.columns))
c3.metric("Missing values", int(df.isna().sum().sum()))

with st.expander("Preview and column profile"):
    st.dataframe(df.head(10), use_container_width=True)
    profile = pd.DataFrame({
        "column": df.columns,
        "type": [str(t) for t in df.dtypes],
        "missing": df.isna().sum().values,
    })
    st.dataframe(profile, use_container_width=True, hide_index=True)

# ---------- chat ----------
for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.write(m["text"])
        else:
            render_assistant(m, key=f"fig-{i}")

question = st.chat_input("Ask a question about your data")
if question:  # chat_input returns text only on the run where the user submits
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            msg = answer(question, df, context)
        idx = len(st.session_state.messages)
        render_assistant(msg, key=f"fig-{idx}")
    st.session_state.messages.append(msg)