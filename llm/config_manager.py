"""Configuration and secure credential reference management for RepoMIND."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dotenv import dotenv_values, set_key


DEFAULT_CONFIG_PATH = Path(".repomind") / "config.json"
LEGACY_CONFIG_PATH = Path(".coderag") / "config.json"
DEFAULT_ENV_PATH = Path(".env")


@dataclass
class LLMConfig:
    """Persisted non-secret LLM configuration (Cloud or Local)."""

    provider_type: str  # "cloud" or "local"
    cloud_provider: str = "groq"
    cloud_base_url: str = "https://api.groq.com/openai/v1"
    cloud_model: str = "llama-3.3-70b-versatile"
    credential_ref: str = "env:LLM_API_KEY"
    local_model_name: str = ""
    local_model_path: str = ""
    inference_backend: str = "transformers"
    context_length: int = 4096
    device_preference: str = "auto"  # "auto", "cuda", "cpu"
    quantization: str = "FP16/FP32"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LLMConfig:
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


class ConfigManager:
    """Manages .repomind/config.json and secure credential storage."""

    def __init__(
        self,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
        env_path: str | Path = DEFAULT_ENV_PATH,
    ):
        self.config_path = Path(config_path)
        self.env_path = Path(env_path)

    def exists(self) -> bool:
        return self.config_path.is_file()

    def load(self) -> LLMConfig | None:
        target_path = self.config_path
        if not target_path.is_file() and target_path == DEFAULT_CONFIG_PATH and LEGACY_CONFIG_PATH.is_file():
            target_path = LEGACY_CONFIG_PATH
        if not target_path.is_file():
            return None
        try:
            raw = json.loads(target_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or raw.get("provider_type") not in {"cloud", "local"}:
                return None
            return LLMConfig.from_dict(raw)
        except Exception:
            return None

    def save(self, config: LLMConfig) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = config.to_dict()
        self.config_path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

    def store_api_key(self, provider_id: str, api_key: str) -> str:
        """Store API key in OS keyring if available, else in gitignored .env."""
        clean_key = api_key.strip()
        if not clean_key:
            raise ValueError("API key cannot be empty.")

        # Prefer OS keyring when installed and functional.
        try:
            import keyring

            service_name = "repomind"
            account_name = f"cloud_{provider_id}"
            keyring.set_password(service_name, account_name, clean_key)
            os.environ["LLM_API_KEY"] = clean_key
            return f"keyring:{service_name}/{account_name}"
        except Exception:
            pass

        # Fallback to gitignored .env file (never tracked in Git).
        if not self.env_path.exists():
            self.env_path.write_text("", encoding="utf-8")
        set_key(str(self.env_path), "LLM_API_KEY", clean_key)
        os.environ["LLM_API_KEY"] = clean_key
        return "env:LLM_API_KEY"

    def resolve_api_key(self, config: LLMConfig | None = None) -> str:
        """Resolve the API key from its credential_ref without logging it."""
        ref = config.credential_ref if config else "env:LLM_API_KEY"

        if ref.startswith("keyring:"):
            try:
                import keyring

                _, target = ref.split(":", 1)
                service_name, account_name = target.split("/", 1)
                secret = keyring.get_password(service_name, account_name)
                return secret.strip() if secret else ""
            except Exception:
                return ""

        for var in ("LLM_API_KEY", "LLAMA_API_KEY", "GROQ_API_KEY"):
            val = (os.getenv(var) or "").strip()
            if val and val != "your_api_key_here":
                return val

        if self.env_path.is_file():
            values = dotenv_values(self.env_path)
            for var in ("LLM_API_KEY", "LLAMA_API_KEY", "GROQ_API_KEY"):
                file_key = str(values.get(var) or "").strip()
                if file_key and file_key != "your_api_key_here":
                    return file_key

        return ""

