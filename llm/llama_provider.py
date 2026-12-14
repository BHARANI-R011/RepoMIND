"""Meta Llama LLM Provider for RepoMIND.

Supports hosted OpenAI-compatible inference endpoints (Groq, Fireworks AI, Meta Model API).
Default model: llama-3.3-70b-versatile
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Iterator, Protocol
import httpx
from dotenv import load_dotenv

# Ensure local .env is loaded
load_dotenv()


class LLMProvider(Protocol):
    """Common interface for RepoMIND LLM providers."""

    def is_available(self) -> tuple[bool, str]: ...

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
        temperature: float = 0.1,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]: ...

    def investigate_bug(
        self,
        error_report: str,
        retrieved_chunks: list[dict[str, Any]],
        temperature: float = 0.1,
    ) -> dict[str, Any]: ...


class LlamaProvider:
    """Manages inference calls to Meta Llama models via hosted APIs."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 2,
        retry_delay: float = 1.0,
    ):
        self.api_key = (
            api_key
            if api_key is not None
            else (
                os.getenv("LLM_API_KEY")
                or os.getenv("LLAMA_API_KEY")
                or os.getenv("GROQ_API_KEY")
                or ""
            )
        ).strip()
        self.base_url = (
            base_url
            if base_url is not None
            else (
                os.getenv("LLM_BASE_URL")
                or os.getenv("LLAMA_BASE_URL")
                or "https://api.groq.com/openai/v1"
            )
        ).rstrip("/")
        self.model = (
            model
            if model is not None
            else (
                os.getenv("LLM_MODEL")
                or os.getenv("LLAMA_MODEL")
                or "llama-3.3-70b-versatile"
            )
        ).strip()
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.retry_delay = max(0.0, float(retry_delay))

    def is_available(self) -> tuple[bool, str]:
        """Check whether the provider is configured with credentials."""
        if not self.api_key:
            return False, "LLAMA_API_KEY is not set. Add it to .env or environment variables."
        return True, f"Configured for model '{self.model}' at '{self.base_url}'"

    def _build_context_prompt(
        self,
        chunks: list[dict[str, Any]],
        max_chunk_chars: int = 2400,
        max_exact_chunk_chars: int = 6000,
        max_context_chars: int = 18000,
    ) -> str:
        """Format retrieved code chunks with strict provenance and size budgets."""
        if not chunks:
            return "No relevant code snippets were retrieved."

        formatted_snippets: list[str] = []
        total_chars = 0

        for idx, chunk in enumerate(chunks, start=1):
            metadata = chunk.get("metadata") or {}
            file_path = metadata.get("file", "unknown_file")
            start_line = metadata.get("start_line", "?")
            end_line = metadata.get("end_line", "?")
            symbol_name = metadata.get("name", "unknown_symbol")
            symbol_type = metadata.get("type", "code")
            raw_code = str(chunk.get("code", "")).strip()

            char_limit = (
                max_exact_chunk_chars
                if chunk.get("match_type") == "exact_symbol"
                else max_chunk_chars
            )
            if len(raw_code) > char_limit:
                code_text = raw_code[:char_limit] + "\n...[source excerpt truncated]..."
            else:
                code_text = raw_code

            snippet = (
                f"--- EVIDENCE SNIPPET #{idx} ---\n"
                f"File: {file_path} (Lines {start_line}-{end_line})\n"
                f"Symbol: {symbol_name} ({symbol_type})\n"
                f"```\n{code_text}\n```"
            )

            if formatted_snippets and total_chars + len(snippet) > max_context_chars:
                break

            formatted_snippets.append(snippet)
            total_chars += len(snippet)

        return "\n\n".join(formatted_snippets)

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
        temperature: float = 0.1,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Generate an evidence-grounded answer to a repository question."""
        available, msg = self.is_available()
        if not available:
            return {
                "success": False,
                "error": msg,
                "answer": "",
                "citations": [],
                "model": self.model,
            }

        context_str = self._build_context_prompt(retrieved_chunks)

        system_prompt = (
            "You are RepoMIND, an expert AI software engineer analyzing a codebase using Meta Llama.\n"
            "Your task is to answer the user's question accurately based STRICTLY on the retrieved code snippets.\n\n"
            "STRICT RULES:\n"
            "1. Ground all explanations in the supplied evidence snippets.\n"
            "2. Whenever referring to code behavior, cite the exact file and line numbers (e.g. `[src/requests/adapters.py:L158-748]`).\n"
            "3. If the retrieved snippets DO NOT contain sufficient evidence to answer the question, explicitly state:\n"
            "   'Insufficient evidence in retrieved code: <explain what is missing>'.\n"
            "4. NEVER invent or hallucinate functions, file paths, methods, or parameters not present in the evidence.\n"
            "5. Distinguish clearly between verified facts directly visible in the code and logical inferences."
        )

        user_prompt = (
            f"### RETRIEVED REPOSITORY EVIDENCE:\n{context_str}\n\n"
            f"### USER QUESTION:\n{question}\n\n"
            f"### INSTRUCTIONS:\n"
            f"Provide a clear, evidence-backed answer citing specific files and line numbers. "
            f"Conclude with a bulleted list of Citations."
        )

        return self._execute_chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            history=history,
        )

    def stream_answer(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
        temperature: float = 0.1,
        history: list[dict[str, str]] | None = None,
    ) -> Iterator[str]:
        """Stream answer tokens from the OpenAI-compatible endpoint."""
        available, msg = self.is_available()
        if not available:
            raise RuntimeError(msg)

        context_str = self._build_context_prompt(retrieved_chunks)
        system_prompt = (
            "You are RepoMIND, an expert AI software engineer analyzing a codebase using Meta Llama.\n"
            "Answer based STRICTLY on the retrieved code snippets and cite exact file and line numbers."
        )
        user_prompt = (
            f"### RETRIEVED REPOSITORY EVIDENCE:\n{context_str}\n\n"
            f"### USER QUESTION:\n{question}"
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_prompt})

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 1500,
            "stream": True,
        }
        with httpx.Client(timeout=self.timeout) as client:
            with client.stream("POST", url, headers=headers, json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk_data = json.loads(data_str)
                        delta = chunk_data.get("choices", [{}])[0].get("delta", {}).get("content")
                        if delta:
                            yield delta
                    except json.JSONDecodeError:
                        continue

    def investigate_bug(
        self,
        error_report: str,
        retrieved_chunks: list[dict[str, Any]],
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        """Generate a structured bug investigation from an error report and retrieved code."""
        available, msg = self.is_available()
        if not available:
            return {
                "success": False,
                "error": msg,
                "answer": "",
                "citations": [],
                "model": self.model,
            }

        context_str = self._build_context_prompt(retrieved_chunks)

        system_prompt = (
            "You are RepoMIND's Bug Investigation Engine powered by Meta Llama.\n"
            "Your task is to analyze a bug report or traceback against retrieved source code snippets.\n\n"
            "STRICT REQUIREMENTS:\n"
            "1. Analyze the error against the retrieved code evidence.\n"
            "2. Identify likely root causes supported by the code.\n"
            "3. Propose a minimal, targeted fix (clearly marked as PROPOSED, NOT VERIFIED).\n"
            "4. Cite exact files, symbols, and line numbers.\n"
            "5. If the retrieved evidence is insufficient to diagnose the bug, state that honestly.\n"
            "6. Explain how the developer can verify the proposed fix (e.g. specific test cases)."
        )

        user_prompt = (
            f"### RETRIEVED REPOSITORY EVIDENCE:\n{context_str}\n\n"
            f"### BUG REPORT / ERROR / TRACEBACK:\n{error_report}\n\n"
            f"### REQUIRED OUTPUT FORMAT:\n"
            f"1. **Summary of Issue**: Concise breakdown of what is failing.\n"
            f"2. **Evidence Analysis**: How the error relates to the retrieved snippets (with line citations).\n"
            f"3. **Likely Cause(s)**: Ranked hypotheses supported by the code.\n"
            f"4. **Proposed Fix (Unverified)**: Minimal code changes or patch suggestion.\n"
            f"5. **Verification Steps**: How the developer should test this fix.\n"
            f"6. **Citations**: Referenced files and line numbers."
        )

        return self._execute_chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
        )

    def _execute_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Call the OpenAI-compatible chat completion endpoint via HTTP."""
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 1500,
        }

        started = time.perf_counter()
        retryable_statuses = {429, 502, 503, 504}
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = None
                for attempt in range(self.max_retries + 1):
                    response = client.post(url, headers=headers, json=payload)
                    if response.status_code not in retryable_statuses or attempt == self.max_retries:
                        break
                    if self.retry_delay > 0:
                        time.sleep(self.retry_delay * (2 ** attempt))

                elapsed_ms = (time.perf_counter() - started) * 1000

                if response.status_code == 401:
                    return {
                        "success": False,
                        "error": "Authentication failed: Invalid API key (HTTP 401). Check LLAMA_API_KEY in .env.",
                        "answer": "",
                        "latency_ms": elapsed_ms,
                        "model": self.model,
                    }
                elif response.status_code == 429:
                    return {
                        "success": False,
                        "error": "Rate limit exceeded (HTTP 429). Please wait before retrying.",
                        "answer": "",
                        "latency_ms": elapsed_ms,
                        "model": self.model,
                    }
                elif response.status_code != 200:
                    return {
                        "success": False,
                        "error": f"API request failed with status {response.status_code}: {response.text}",
                        "answer": "",
                        "latency_ms": elapsed_ms,
                        "model": self.model,
                    }

                data = response.json()
                choices = data.get("choices") or []
                if not choices:
                    return {
                        "success": False,
                        "error": "No completion choice returned by model.",
                        "answer": "",
                        "latency_ms": elapsed_ms,
                        "model": self.model,
                    }

                answer_text = choices[0].get("message", {}).get("content", "")
                usage = data.get("usage", {})

                return {
                    "success": True,
                    "answer": answer_text,
                    "model": self.model,
                    "latency_ms": elapsed_ms,
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "error": None,
                }

        except httpx.ConnectTimeout:
            return {
                "success": False,
                "error": f"Connection timed out after {self.timeout}s connecting to {self.base_url}.",
                "answer": "",
                "latency_ms": (time.perf_counter() - started) * 1000,
                "model": self.model,
            }
        except httpx.HTTPError as exc:
            return {
                "success": False,
                "error": f"HTTP error occurred: {exc}",
                "answer": "",
                "latency_ms": (time.perf_counter() - started) * 1000,
                "model": self.model,
            }
        except Exception as exc:
            return {
                "success": False,
                "error": f"Unexpected error during model inference: {exc}",
                "answer": "",
                "latency_ms": (time.perf_counter() - started) * 1000,
                "model": self.model,
            }

