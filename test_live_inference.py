"""Live test script to verify Meta Llama API integration on CodeRAG."""

from __future__ import annotations

import os
from dotenv import load_dotenv
from qa.assistant import CodeRAGAssistant
from llm.llama_provider import LlamaProvider


def mask_key(key: str) -> str:
    if not key or len(key) < 8:
        return "***"
    return f"{key[:4]}...{key[-4:]}"


def main():
    load_dotenv()
    api_key = os.getenv("LLAMA_API_KEY") or os.getenv("GROQ_API_KEY") or ""
    base_url = os.getenv("LLAMA_BASE_URL", "https://api.groq.com/openai/v1")
    model = os.getenv("LLAMA_MODEL", "llama-3.3-70b-versatile")

    print("=" * 64)
    print("CodeRAG — Live Meta Llama Inference Verification")
    print("=" * 64)
    print(f"API Endpoint : {base_url}")
    print(f"Model ID     : {model}")
    print(f"API Key      : {mask_key(api_key)}")

    if not api_key:
        print("\n[ERROR] No API key detected!")
        print("Please create or edit C:\\CodeRAG\\.env and add:")
        print("LLAMA_API_KEY=gsk_your_actual_key_here")
        return

    print("\n[1/2] Connecting to CodeRAG Retriever & Meta Llama Provider...")
    provider = LlamaProvider(api_key=api_key, base_url=base_url, model=model)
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
