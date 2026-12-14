"""Live test script to verify Cloud LLM API integration on CodeRAG."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm.cloud_provider import CloudLLMProvider
from llm.config_manager import ConfigManager
from qa.assistant import CodeRAGAssistant


def mask_key(key: str) -> str:
    if not key or len(key) < 8:
        return "***"
    return f"{key[:4]}...{key[-4:]}"


def main() -> None:
    load_dotenv()
    cfg_mgr = ConfigManager()
    saved = cfg_mgr.load()

    if saved and saved.provider_type == "cloud":
        provider_id = saved.cloud_provider
        base_url = saved.cloud_base_url
        model = saved.cloud_model
        api_key = cfg_mgr.resolve_api_key(saved)
    else:
        provider_id = os.getenv("LLM_PROVIDER", "groq")
        base_url = os.getenv("LLM_BASE_URL") or os.getenv("LLAMA_BASE_URL") or "https://api.groq.com/openai/v1"
        model = os.getenv("LLM_MODEL") or os.getenv("LLAMA_MODEL") or "llama-3.3-70b-versatile"
        api_key = cfg_mgr.resolve_api_key(None)

    print("=" * 64)
    print("RepoMIND — Live Cloud LLM Inference Verification")
    print("=" * 64)
    print(f"Provider     : {provider_id}")
    print(f"API Endpoint : {base_url}")
    print(f"Model ID     : {model}")
    print(f"API Key      : {mask_key(api_key)}")

    if not api_key:
        print("\n[ERROR] No Cloud API key detected!")
        print("Run `python main.py setup` (Option 1: Cloud LLM) or add LLM_API_KEY to .env.")
        return

    print("\n[1/2] Connecting to RepoMIND Retriever & Cloud LLM Provider...")
    provider = CloudLLMProvider(
        provider_id=provider_id,
        api_key=api_key,
        base_url=base_url,
        model=model,
    )
    assistant = CodeRAGAssistant(provider=provider)

    test_query = "Where and how does HTTPAdapter initialize urllib3 connection pools?"
    print(f"\n[2/2] Running query: '{test_query}'...")
    res = assistant.ask(test_query, n_results=4)

    if not res["success"]:
        print(f"\n[FAILURE] Model call failed: {res.get('error')}")
        return

    print("\n" + "=" * 64)
    print(f"SUCCESS! Response received in {res['latency_ms']:.1f}ms")
    print(f"Model: {res['model']}")
    print(f"Tokens: Prompt={res['prompt_tokens']}, Completion={res['completion_tokens']}")
    print("=" * 64)
    print("\nAI Generated Answer:")
    print(res["answer"])

    print("\nRetrieved Source Chunks Used as Evidence:")
    for idx, chunk in enumerate(res["retrieved_chunks"], start=1):
        meta = chunk.get("metadata", {})
        print(f"  [{idx}] {meta.get('file')} (Lines {meta.get('start_line')}-{meta.get('end_line')}) - {meta.get('name')}")


if __name__ == "__main__":
    main()
