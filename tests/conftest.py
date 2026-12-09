# conftest.py - pytest loads this before every test file.
import pytest

from agent import llm


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    """Every test runs with NO Gemini key and no cached client.

    agent/llm.py calls load_dotenv() at import, so a developer's real key from .env could
    otherwise be in the environment. Removing it proves the tests don't need a key, and
    guarantees no test can spend real API quota by accident.
    """
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)   # the SDK checks this one too
    monkeypatch.setattr(llm, "_client", None)
