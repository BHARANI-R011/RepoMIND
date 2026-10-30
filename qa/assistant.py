"""CodeRAG Assistant orchestrating retrieval and Meta Llama code reasoning."""

from __future__ import annotations

import re
from typing import Any
from retrieval.retriever import CodeRetriever
from llm.llama_provider import LlamaProvider


class CodeRAGAssistant:
    """Orchestrates hybrid code retrieval and Meta Llama evidence-based answering."""

    def __init__(
        self,
        retriever: CodeRetriever | None = None,
        provider: LlamaProvider | None = None,
        chroma_path: str = "data/chroma_db",
        collection_name: str = "code_chunks",
    ):
        if retriever is not None:
            self.retriever = retriever
        else:
            self.retriever = CodeRetriever(
                chroma_path=chroma_path,
                collection_name=collection_name,
            )

        self.provider = provider or LlamaProvider()

    def ask(self, question: str, n_results: int = 5) -> dict[str, Any]:
        """Retrieve relevant code snippets and answer using Meta Llama."""
        question = question.strip()
        if not question:
            return {"success": False, "error": "Question cannot be empty."}

        # 1. Retrieve evidence
        retrieved_chunks = self.retriever.retrieve(question, n_results=n_results)

        # 2. Query Meta Llama provider
        llm_response = self.provider.generate_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )

        return {
            "success": llm_response.get("success", False),
            "question": question,
            "answer": llm_response.get("answer", ""),
            "model": llm_response.get("model", ""),
            "latency_ms": llm_response.get("latency_ms", 0.0),
            "prompt_tokens": llm_response.get("prompt_tokens", 0),
            "completion_tokens": llm_response.get("completion_tokens", 0),
            "retrieved_chunks": retrieved_chunks,
            "error": llm_response.get("error"),
        }

    def investigate_bug(self, error_report: str, n_results: int = 6) -> dict[str, Any]:
        """Diagnose a bug or traceback by extracting identifiers and retrieving evidence."""
        error_report = error_report.strip()
        if not error_report:
            return {"success": False, "error": "Error report cannot be empty."}

        # Extract symbols, file paths, or exception names from the report
        search_query = self._extract_search_terms(error_report)

        # 1. Retrieve evidence
        retrieved_chunks = self.retriever.retrieve(search_query, n_results=n_results)

        # 2. Call Meta Llama bug investigator
        llm_response = self.provider.investigate_bug(
            error_report=error_report,
            retrieved_chunks=retrieved_chunks,
        )

        return {
            "success": llm_response.get("success", False),
            "error_report": error_report,
            "search_query": search_query,
            "diagnosis": llm_response.get("answer", ""),
            "model": llm_response.get("model", ""),
            "latency_ms": llm_response.get("latency_ms", 0.0),
            "prompt_tokens": llm_response.get("prompt_tokens", 0),
            "completion_tokens": llm_response.get("completion_tokens", 0),
            "retrieved_chunks": retrieved_chunks,
            "error": llm_response.get("error"),
        }

    @staticmethod
    def _extract_search_terms(error_text: str) -> str:
        """Extract meaningful symbol names and error types from tracebacks or reports."""
        terms: list[str] = []

        # Find exception class names at line start or after a dot, e.g. InvalidSchema, ConnectionError
        exc_line_matches = re.findall(r"(?:[a-zA-Z0-9_.]+\.)?([A-Z][a-zA-Z0-9_]+):", error_text)
        terms.extend(exc_line_matches)

        # Find general CamelCase error/exception patterns
        exc_matches = re.findall(r"\b([A-Z][a-zA-Z0-9_]*(?:Error|Exception|Warning|Fault|Schema|Timeout|Issue))\b", error_text)
        terms.extend(exc_matches)

        # Find method calls, e.g. .get_adapter( or send(
        call_matches = re.findall(r"\.([a-zA-Z_][a-zA-Z0-9_]+)\(", error_text)
        terms.extend(call_matches)

        # Find function/method names from traceback (File "...", line X, in function_name)
        func_matches = re.findall(r'in\s+([a-zA-Z_][a-zA-Z0-9_]*)', error_text)
        terms.extend(func_matches)

        # Find CamelCase classes or snake_case identifiers
        ident_matches = re.findall(r"\b[A-Za-z_][a-zA-Z0-9_]{3,}\b", error_text)
        # Filter out common stop words
        common_words = {
            "traceback", "file", "line", "most", "recent", "call", "last",
            "during", "handling", "module", "none", "true", "false", "self"
        }
        filtered = [m for m in ident_matches if m.lower() not in common_words]
        terms.extend(filtered[:8])

        if terms:
            # Preserve order while removing duplicates
            seen = set()
            unique = [t for t in terms if not (t in seen or seen.add(t))]
            return " ".join(unique[:10])

        # Fallback to the first 150 characters if no specific symbols matched
        return error_text[:150]
