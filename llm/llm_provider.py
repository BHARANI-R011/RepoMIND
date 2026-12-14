"""Shared LLM provider protocol and prompt-building utilities for RepoMIND."""

from __future__ import annotations

from typing import Any, Protocol


class LLMProvider(Protocol):
    """Common interface implemented by both Cloud and Local RepoMIND LLM providers."""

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


def build_context_prompt(
    chunks: list[dict[str, Any]],
    max_chunk_chars: int = 2400,
    max_exact_chunk_chars: int = 6000,
    max_context_chars: int = 18000,
) -> str:
    """Format retrieved code chunks with provenance headers and size budgets."""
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


def build_qa_prompts(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
    *,
    max_context_chars: int = 18000,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for evidence-grounded repository Q&A."""
    context_str = build_context_prompt(
        retrieved_chunks,
        max_context_chars=max_context_chars,
    )
    system_prompt = (
        "You are RepoMIND, an expert AI software engineer analyzing a codebase.\n"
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
    return system_prompt, user_prompt


def build_bug_prompts(
    error_report: str,
    retrieved_chunks: list[dict[str, Any]],
    *,
    max_context_chars: int = 18000,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for structured bug/traceback diagnosis."""
    context_str = build_context_prompt(
        retrieved_chunks,
        max_context_chars=max_context_chars,
    )
    system_prompt = (
        "You are RepoMIND's Bug Investigation Engine.\n"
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
    return system_prompt, user_prompt

