"""Unit tests for Meta Llama provider."""

from llm.llama_provider import LlamaProvider


def test_provider_availability_without_key():
    provider = LlamaProvider(api_key="")
    available, msg = provider.is_available()
    assert not available
    assert "LLAMA_API_KEY is not set" in msg


def test_provider_availability_with_key(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLAMA_MODEL", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLAMA_BASE_URL", raising=False)
    provider = LlamaProvider(api_key="gsk_test_key_12345")
    available, msg = provider.is_available()
    assert available
    assert "llama-3.3-70b-versatile" in msg


def test_context_prompt_formatting():
    provider = LlamaProvider(api_key="gsk_test_key_12345")
    chunks = [
        {
            "code": "def send(request): pass",
            "metadata": {
                "file": "src/requests/adapters.py",
                "start_line": 450,
                "end_line": 490,
                "name": "send",
                "type": "method",
            },
        }
    ]
    prompt = provider._build_context_prompt(chunks)
    assert "src/requests/adapters.py (Lines 450-490)" in prompt
    assert "Symbol: send (method)" in prompt
    assert "def send(request): pass" in prompt


def test_unconfigured_provider_fails_gracefully():
    provider = LlamaProvider(api_key="")
    res = provider.generate_answer("How does HTTPAdapter work?", [])
    assert not res["success"]
    assert "LLAMA_API_KEY is not set" in res["error"]

