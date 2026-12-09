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


# ---------- errors become friendly LLMError ----------
def api_error(cls, code, status):
    return cls(code, {"error": {"code": code, "message": "details", "status": status}})


@pytest.fixture
def no_sleep(monkeypatch):
    waits = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    return waits


def test_server_error_is_retried_then_succeeds(fake_client, no_sleep):
    client = fake_client(api_error(llm.errors.ServerError, 503, "UNAVAILABLE"), text_response("ok"))
    assert llm.summarize_result("q", "1")["text"] == "ok"
    assert client.models.calls == 2 and no_sleep == [2]


def test_server_error_gives_up_after_4_tries(fake_client, no_sleep):
    fake_client(*[api_error(llm.errors.ServerError, 503, "UNAVAILABLE")] * 4)
    with pytest.raises(llm.LLMError, match="busy"):
        llm.ask_for_code("q", "ctx")
    assert no_sleep == [2, 4, 8]


def test_rate_limit_is_not_retried(fake_client, no_sleep):
    client = fake_client(api_error(llm.errors.ClientError, 429, "RESOURCE_EXHAUSTED"))
    with pytest.raises(llm.LLMError, match="usage limit"):   # eval/run_eval.py relies on this wording
        llm.ask_for_code("q", "ctx")
    assert client.models.calls == 1 and no_sleep == []


def test_network_error_types_include_the_sdk_transport():
    # Builtins plus TransportError from httpx and/or httpx2, whichever the SDK can use here.
    assert len(llm.NETWORK_ERRORS) > 2


@pytest.mark.parametrize("make_error", [lambda: ConnectionError("no route"),
                                        lambda: llm.NETWORK_ERRORS[-1]("connect failed")])
def test_network_error_is_retried_then_friendly(fake_client, no_sleep, make_error):
    fake_client(*[make_error() for _ in range(4)])
    with pytest.raises(llm.LLMError, match="Could not reach"):
        llm.ask_for_code("q", "ctx")
    assert no_sleep == [2, 4, 8]


def test_network_error_recovers(fake_client, no_sleep):
    fake_client(ConnectionError("blip"), code_response("print(2)"))
    assert llm.ask_for_code("q", "ctx")["code"] == "print(2)"


def test_blocked_prompt(fake_client):
    fake_client(types.GenerateContentResponse(
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason="SAFETY")))
    with pytest.raises(llm.LLMError, match="declined"):
        llm.ask_for_code("q", "ctx")


def test_blocked_answer(fake_client):
    fake_client(types.GenerateContentResponse(candidates=[types.Candidate(finish_reason="SAFETY")]))
    with pytest.raises(llm.LLMError, match="declined"):
        llm.summarize_result("q", "1")


@pytest.mark.parametrize("response", [
    types.GenerateContentResponse(candidates=[]),                     # no candidates at all
    text_response(""),                                                # empty text
    text_response("   \n"),                                           # whitespace only
])
def test_empty_answer(fake_client, response):
    fake_client(response)
    with pytest.raises(llm.LLMError, match="empty answer"):
        llm.ask_for_code("q", "ctx")


def test_function_call_without_code(fake_client):
    call = types.FunctionCall(name="run_python")   # args missing
    fake_client(types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=[types.Part(function_call=call)]))]))
    with pytest.raises(llm.LLMError, match="incomplete"):
        llm.ask_for_code("q", "ctx")


def test_missing_usage_counts_zero_tokens(fake_client):
    fake_client(types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=[types.Part(text="hi")]))]))
    assert llm.ask_for_code("q", "ctx")["tokens"] == (0, 0)
