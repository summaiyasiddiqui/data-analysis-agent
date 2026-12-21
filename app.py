# app.py - Streamlit UI. Streamlit re-runs this whole file on every interaction,
# so anything that must survive (chat history) lives in st.session_state.
import hmac
import io
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.io as pio
import streamlit as st

from agent.context import build_data_context
from agent.pipeline import answer_question
from agent.llm import LLMError
from agent.starters import fallback_questions, get_starter_questions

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


# ---------- limits and access (app only) ----------
# All counting lives here, in the UI. agent/llm.py and agent/pipeline.py know nothing about
# it, so the eval can never be blocked by these limits.
# Values come from Streamlit secrets with the defaults below. Secret VALUES are never
# printed, logged or put in a message; only their names appear in this file.

def _secret(name: str, default=None):
    try:
        return st.secrets.get(name, default)
    except FileNotFoundError:     # no secrets file at all (StreamlitSecretNotFoundError)
        return default


def _int_secret(name: str, default: int) -> int:
    try:
        value = int(_secret(name, default))
    except (TypeError, ValueError):
        return default            # a bad value falls back silently: never echo it
    return value if value >= 0 else default


DAILY_LIMIT = _int_secret("DAILY_LIMIT", 100)     # model requests per UTC day, whole app
SESSION_LIMIT = _int_secret("SESSION_LIMIT", 15)  # questions per visitor session
# The most requests one question can send: 3 code attempts (pipeline's max_retries=2)
# plus 1 insight. A question only starts if this much daily headroom is left.
QUESTION_HEADROOM = 4

DAILY_LIMIT_MSG = ("This demo has used its AI requests for today. The limit resets at "
                   "midnight UTC, so please come back then. Thanks for trying it!")
SESSION_LIMIT_MSG = (f"You've asked {SESSION_LIMIT} questions, the limit for one visit. "
                     "Thanks for trying the app!")


class _DailyCounter:
    """Check and take in ONE locked step, so two visitors asking at the same moment
    can't both pass the check and overshoot the limit."""

    def __init__(self, limit: int):
        self._lock = threading.Lock()
        self._limit = limit
        self._used = 0

    def try_reserve(self, n: int) -> bool:
        with self._lock:
            if self._limit - self._used < n:
                return False
            self._used += n
            return True

    def release(self, n: int):
        """Hand back the part of a reservation that wasn't used."""
        with self._lock:
            self._used -= n


@st.cache_resource(max_entries=2)
def _daily_counter(utc_day: str) -> _DailyCounter:
    """One counter per UTC day, shared by every session of this server: a new day
    gets a fresh counter, which is the reset at midnight UTC.
    The count is held in memory only, so it ALSO resets whenever the app restarts
    (redeploy, sleep, crash). It is a spending guard, not an exact quota."""
    return _DailyCounter(DAILY_LIMIT)


def today_counter() -> _DailyCounter:
    return _daily_counter(datetime.now(timezone.utc).strftime("%Y-%m-%d"))


def requests_used(msg: dict) -> int:
    """Requests one question sent to the model (never more than QUESTION_HEADROOM)."""
    if "attempts" not in msg:
        # An LLMError (or crash) gives no count, and llm.py may have retried inside it:
        # assume the worst case.
        return QUESTION_HEADROOM
    return min(msg["attempts"] + (1 if msg.get("insight") else 0), QUESTION_HEADROOM)


# Optional access code: off when ACCESS_CODE is missing or empty.
ACCESS_CODE = str(_secret("ACCESS_CODE", "") or "")
# Wrong attempts allowed per session. NOTE: a page refresh starts a new session and resets
# this count, so it only slows down guessing by hand. It is NOT real brute-force protection.
MAX_CODE_ATTEMPTS = 5


def _check_access_code():
    """Runs once per submitted code (on_change), before the script reruns."""
    entered = st.session_state.get("access_code_input", "")
    st.session_state.access_code_input = ""          # never keep the typed code around
    if not entered:
        return
    if hmac.compare_digest(entered.encode("utf-8"), ACCESS_CODE.encode("utf-8")):
        st.session_state.access_ok = True
    else:
        st.session_state.code_failures = st.session_state.get("code_failures", 0) + 1


if ACCESS_CODE and not st.session_state.get("access_ok"):
    failures = st.session_state.get("code_failures", 0)
    if failures >= MAX_CODE_ATTEMPTS:
        st.error("Too many wrong access codes. Ask the person who shared the link "
                 "with you for the right one.")
        st.stop()
    st.info("This demo needs an access code. Ask the person who shared the link with you.")
    st.text_input("Access code", type="password", key="access_code_input",
                  on_change=_check_access_code)
    if failures:
        left = MAX_CODE_ATTEMPTS - failures
        st.error(f"That access code isn't right. {left} attempt(s) left.")
    st.stop()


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
    (_df starts with an underscore, so it is not part of the cache key.)
    This body runs only on a cache miss, so a cached load costs no request."""
    result = _counted_starters(_df, data_context)
    if result["source"] != "llm":
        raise _FallbackNotCached(result)
    return result


def _counted_starters(df: pd.DataFrame, data_context: str) -> dict:
    """The one place the starter call is made: adds 1 to today's count, or skips the
    model and uses the generic questions when no daily requests are left."""
    if not today_counter().try_reserve(1):
        return {"questions": fallback_questions(df), "source": "fallback", "tokens": (0, 0)}
    return get_starter_questions(df, data_context)


def starters_for(df: pd.DataFrame, data_context: str, sample_name: str | None) -> dict:
    if sample_name is None:   # an uploaded file: private to this session, never shared
        return _counted_starters(df, data_context)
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

# Per-session limit: questions only (data loads don't count). Not reset when the data
# source changes, so switching files doesn't give a visitor a new allowance.
st.session_state.setdefault("questions_asked", 0)
if st.session_state.questions_asked >= SESSION_LIMIT:
    st.info(SESSION_LIMIT_MSG)
    st.chat_input("Question limit reached for this visit", disabled=True)
    question = None
else:
    question = st.chat_input("Ask a question about your data") or clicked

# Reserve the worst case BEFORE asking, then hand back what wasn't used. The same counter
# object is used for both, even if the answer finishes after midnight UTC.
counter = today_counter()
if question and not counter.try_reserve(QUESTION_HEADROOM):
    st.warning(DAILY_LIMIT_MSG)       # not sent, and not counted against the visitor
    question = None

if question:  # chat_input returns text only on the run where the user submits
    st.session_state.questions_asked += 1
    # Build the history BEFORE adding the new question, so it isn't sent twice.
    history = build_history(st.session_state.messages)

    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        used = QUESTION_HEADROOM
        try:
            with st.spinner("Thinking..."):
                msg = answer(question, df, context, history)
            used = requests_used(msg)
        finally:
            counter.release(QUESTION_HEADROOM - used)
        idx = len(st.session_state.messages)
        render_assistant(msg, key=f"fig-{idx}")
    st.session_state.messages.append(msg)
    if st.session_state.questions_asked >= SESSION_LIMIT:
        st.rerun()    # that was the last one: redraw now with the input box disabled
    st.caption(PRIVACY_NOTE)