import pytest


@pytest.fixture(autouse=True)
def _no_key_from_this_machine(monkeypatch):
    """Tests never pick up a real OpenRouter key from the Keychain or the Proptonomy settings (r1ai.jev.openrouter_key)."""
    monkeypatch.setenv("R1AI_NO_KEY_LOOKUP", "1")
