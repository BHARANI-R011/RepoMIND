"""Cloud LLM provider catalog, credential validation, and OpenAI-compatible client."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from llm.llama_provider import LlamaProvider


@dataclass(frozen=True)
class CloudProviderSpec:
    id: str
    name: str
    base_url: str
    default_model: str
    models: tuple[str, ...]


CLOUD_PROVIDERS: dict[str, CloudProviderSpec] = {
    "groq": CloudProviderSpec(
        id="groq",
        name="Groq (Meta Llama)",
        base_url="https://api.groq.com/openai/v1",
        default_model="llama-3.3-70b-versatile",
        models=("llama-3.3-70b-versatile", "llama-3.1-8b-instant"),
    ),
    "fireworks": CloudProviderSpec(
        id="fireworks",
        name="Fireworks AI",
        base_url="https://api.fireworks.ai/inference/v1",
        default_model="accounts/fireworks/models/llama-v3p3-70b-instruct",
        models=("accounts/fireworks/models/llama-v3p3-70b-instruct",),
    ),
    "openrouter": CloudProviderSpec(
        id="openrouter",
        name="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        default_model="meta-llama/llama-3.3-70b-instruct",
        models=("meta-llama/llama-3.3-70b-instruct", "qwen/qwen-2.5-coder-32b-instruct"),
    ),
    "together": CloudProviderSpec(
        id="together",
        name="Together AI",
        base_url="https://api.together.xyz/v1",
        default_model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
        models=("meta-llama/Llama-3.3-70B-Instruct-Turbo",),
    ),
    "openai": CloudProviderSpec(
        id="openai",
        name="OpenAI",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        models=("gpt-4o-mini", "gpt-4o"),
    ),
    "gemini": CloudProviderSpec(
        id="gemini",
        name="Google Gemini (OpenAI-Compatible)",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        default_model="gemini-3.5-flash-lite",
        models=("gemini-3.5-flash-lite", "gemini-flash-latest", "gemini-2.5-pro"),
    ),
    "custom": CloudProviderSpec(
        id="custom",
        name="Custom OpenAI-Compatible Endpoint",
        base_url="https://api.groq.com/openai/v1",
        default_model="llama-3.3-70b-versatile",
        models=(),
    ),
}


def validate_cloud_credentials(
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: float = 15.0,
    client_factory: Any = None,
) -> tuple[bool, str]:
    """Validate API key and model connectivity without logging or exposing the key."""
    clean_key = api_key.strip()
    if not clean_key:
        return False, "API key cannot be empty."

    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {clean_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model.strip(),
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 4,
        "temperature": 0.0,
    }

    try:
        ctx = client_factory(timeout=timeout) if client_factory else httpx.Client(timeout=timeout)
        with ctx as client:
            response = client.post(url, headers=headers, json=payload)

        if response.status_code == 200:
            return True, f"Connection verified for model '{model}'."
        if response.status_code == 401:
            return False, "Authentication failed (HTTP 401): Invalid API key."
        if response.status_code == 403:
            return False, "Access denied (HTTP 403): Check API key permissions."
        if response.status_code == 404:
            return False, f"Model or endpoint not found (HTTP 404): verify model '{model}' and base URL."
        if response.status_code == 429:
            return False, "Rate limit exceeded (HTTP 429): Key is likely valid, but quota is currently limited."
        return False, f"API check failed with HTTP {response.status_code}."
    except httpx.ConnectTimeout:
        return False, f"Connection timed out after {timeout}s reaching {base_url}."
    except httpx.ConnectError:
        return False, "Network error: Could not connect to cloud provider. Check your internet connection."
    except httpx.HTTPError as exc:
        return False, f"HTTP error during validation: {type(exc).__name__}"
    except Exception as exc:
        return False, f"Unexpected validation error: {type(exc).__name__}"


class CloudLLMProvider(LlamaProvider):
    """Cloud LLM provider reusing RepoMIND's OpenAI-compatible LlamaProvider."""

    def __init__(
        self,
        *,
        provider_id: str = "groq",
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 30.0,
    ):
        spec = CLOUD_PROVIDERS.get(provider_id)
        resolved_base = base_url or (spec.base_url if spec else None)
        resolved_model = model or (spec.default_model if spec else None)
        super().__init__(
            api_key=api_key,
            base_url=resolved_base,
            model=resolved_model,
            timeout=timeout,
        )
        self.provider_id = provider_id

