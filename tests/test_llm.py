# Tests for agent/llm.py. The Gemini client is always faked: no network, no key.
import pytest
from google.genai import types

from agent import llm


# ---------- fakes ----------
class FakeModels:
    """Stands in for client.models. Returns (or raises) the given outcomes in order."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def generate_content(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeClient:
    def __init__(self, outcomes):
        self.models = FakeModels(outcomes)


def text_response(text):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text=text)]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=100, candidates_token_count=20))


def code_response(code):
    call = types.FunctionCall(name="run_python", args={"code": code})
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(function_call=call)]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=100, candidates_token_count=20))


@pytest.fixture
def fake_client(monkeypatch):
    def install(*outcomes):
        client = FakeClient(outcomes)
        monkeypatch.setattr(llm, "_client", client)
        return client
    return install


# ---------- lazy client ----------
def test_import_does_not_create_client():
    # conftest resets _client; nothing in this module creates one until a call is made.
    assert llm._client is None


def test_missing_key_is_a_friendly_error():
    # conftest has removed every key from the environment.
    with pytest.raises(llm.LLMError, match="No Gemini API key"):
        llm.get_client()


def test_client_is_created_once(monkeypatch):
    created = []
    monkeypatch.setattr(llm.genai, "Client", lambda: created.append(1) or object())
    assert llm.get_client() is llm.get_client()
    assert len(created) == 1


# ---------- normal replies ----------
def test_code_reply(fake_client):
    fake_client(code_response("print(1)"))
    r = llm.ask_for_code("q", "ctx")
    assert r == {"code": "print(1)", "text": None, "tokens": (100, 20)}


def test_text_reply(fake_client):
    fake_client(text_response("There is no cost column."))
    r = llm.ask_for_code("q", "ctx")
    assert r["code"] is None and r["text"] == "There is no cost column."


def test_summary_reply(fake_client):
    fake_client(text_response("The total is 6."))
    assert llm.summarize_result("q", "6")["text"] == "The total is 6."
