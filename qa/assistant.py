"""RepoMIND Assistant orchestrating retrieval and LLM code reasoning."""

from __future__ import annotations

import inspect
import re
from typing import Any
from retrieval.retriever import CodeRetriever
from llm.llama_provider import LlamaProvider, LLMProvider


class RepoMINDAssistant:
    """Orchestrates hybrid code retrieval and evidence-based LLM answering."""

    def __init__(
        self,
        retriever: CodeRetriever | None = None,
        provider: LLMProvider | None = None,
        chroma_path: str = "data/chroma_db",
        collection_name: str = "code_chunks",
        embedder: Any = None,
        max_history_turns: int = 4,
    ):
        if retriever is not None:
            self.retriever = retriever
        else:
            self.retriever = CodeRetriever(
                chroma_path=chroma_path,
                collection_name=collection_name,
                embedder=embedder,
            )

        self.provider = provider or LlamaProvider()
        self.max_history_turns = max(0, int(max_history_turns))
        self.history: list[dict[str, str]] = []

    def clear_history(self) -> None:
        """Reset conversation history."""
        self.history.clear()

    def _record_turn(self, user_text: str, assistant_text: str) -> None:
        if self.max_history_turns <= 0:
            return
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": assistant_text})
        max_messages = self.max_history_turns * 2
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    @staticmethod
    def verify_citations(
        answer_text: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Verify file/line citations in LLM output against retrieved chunk metadata."""
        if not answer_text:
            return []

        pattern = re.compile(
            r"([A-Za-z0-9_./\\-]+\.(?:py|java|tsx?|jsx?|mjs|cjs|md|toml|ya?ml|properties|xml))"
            r"(?::L?(\d+)(?:-L?(\d+))?)?"
        )
        seen: set[tuple[str, int | None, int | None]] = set()
        results: list[dict[str, Any]] = []

        for raw_file, s_line, e_line in pattern.findall(answer_text):
            norm_file = raw_file.replace("\\", "/").lstrip("./")
            start = int(s_line) if s_line else None
            end = int(e_line) if e_line else start
            key = (norm_file, start, end)
            if key in seen:
                continue
            seen.add(key)

            matched_chunk = None
            for chunk in retrieved_chunks:
                meta = chunk.get("metadata") or {}
                c_file = str(meta.get("file") or "").replace("\\", "/")
                if not (
                    c_file == norm_file
                    or c_file.endswith("/" + norm_file)
                    or norm_file.endswith("/" + c_file)
                ):
                    continue
                if start is None:
                    matched_chunk = meta
                    break
                c_start = int(meta.get("start_line") or 0)
                c_end = int(meta.get("end_line") or 0)
                if c_start <= start <= c_end and (end is None or c_start <= end <= c_end):
                    matched_chunk = meta
                    break

            results.append({
                "file": norm_file,
                "start_line": start,
                "end_line": end,
                "verified": matched_chunk is not None,
                "symbol": (matched_chunk or {}).get("name"),
            })

        return results

    def ask(self, question: str, n_results: int = 5) -> dict[str, Any]:
        """Retrieve relevant code snippets and answer using Meta Llama."""
        question = question.strip()
        if not question:
            return {"success": False, "error": "Question cannot be empty."}

        # 1. Retrieve evidence
        try:
            retrieved_chunks = self.retriever.retrieve(question, n_results=n_results)
        except Exception as exc:
            return {"success": False, "question": question, "error": f"Retrieval failed: {exc}", "retrieved_chunks": [], "verified_citations": []}

        # 2. Query LLM provider (passing history only when supported)
        gen_kwargs: dict[str, Any] = {
            "question": question,
            "retrieved_chunks": retrieved_chunks,
        }
        if self.history and "history" in inspect.signature(self.provider.generate_answer).parameters:
            gen_kwargs["history"] = list(self.history)

        llm_response = self.provider.generate_answer(**gen_kwargs)
        answer_text = llm_response.get("answer", "")
        if llm_response.get("success") and answer_text:
            self._record_turn(question, answer_text)

        verified_citations = self.verify_citations(answer_text, retrieved_chunks)

        return {
            "success": llm_response.get("success", False),
            "question": question,
            "answer": answer_text,
            "model": llm_response.get("model", ""),
            "latency_ms": llm_response.get("latency_ms", 0.0),
            "prompt_tokens": llm_response.get("prompt_tokens", 0),
            "completion_tokens": llm_response.get("completion_tokens", 0),
            "retrieved_chunks": retrieved_chunks,
            "verified_citations": verified_citations,
            "error": llm_response.get("error"),
        }

    def investigate_bug(self, error_report: str, n_results: int = 6) -> dict[str, Any]:
        """Diagnose a bug or traceback by extracting identifiers and retrieving evidence."""
        error_report = error_report.strip()
        if not error_report:
            return {"success": False, "error": "Error report cannot be empty."}

        # 1. Direct stack-frame localization when file + line are present
        location_hits: list[dict[str, Any]] = []
        locate_fn = getattr(self.retriever, "retrieve_by_location", None)
        if callable(locate_fn):
            for file_hint, line_num in self._extract_stack_locations(error_report):
                for hit in locate_fn(file_hint, line_num):
                    location_hits.append(hit)

        # 2. Extract symbols, file paths, or exception names for hybrid retrieval
        search_query = self._extract_search_terms(error_report)
        try:
            retrieved_chunks = self.retriever.retrieve(search_query, n_results=n_results)
        except Exception as exc:
            return {"success": False, "error_report": error_report, "search_query": search_query, "error": f"Retrieval failed: {exc}", "retrieved_chunks": [], "verified_citations": []}

        if location_hits:
            merged: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            loc_budget = max(1, n_results // 2) if retrieved_chunks else n_results
            for chunk in location_hits:
                if len(merged) >= loc_budget:
                    break
                cid = str(chunk.get("chunk_id") or "")
                if cid and cid in seen_ids:
                    continue
                if cid:
                    seen_ids.add(cid)
                merged.append(chunk)
            for chunk in [*retrieved_chunks, *location_hits]:
                if len(merged) >= n_results:
                    break
                cid = str(chunk.get("chunk_id") or "")
                if cid and cid in seen_ids:
                    continue
                if cid:
                    seen_ids.add(cid)
                merged.append(chunk)
            retrieved_chunks = merged

        # 3. Call Meta Llama bug investigator
        llm_response = self.provider.investigate_bug(
            error_report=error_report,
            retrieved_chunks=retrieved_chunks,
        )

        diagnosis_text = llm_response.get("answer", "")
        verified_citations = self.verify_citations(diagnosis_text, retrieved_chunks)

        return {
            "success": llm_response.get("success", False),
            "error_report": error_report,
            "search_query": search_query,
            "diagnosis": diagnosis_text,
            "model": llm_response.get("model", ""),
            "latency_ms": llm_response.get("latency_ms", 0.0),
            "prompt_tokens": llm_response.get("prompt_tokens", 0),
            "completion_tokens": llm_response.get("completion_tokens", 0),
            "retrieved_chunks": retrieved_chunks,
            "verified_citations": verified_citations,
            "error": llm_response.get("error"),
        }

    @staticmethod
    def _extract_stack_locations(error_text: str) -> list[tuple[str, int]]:
        """Extract (file_hint, line_number) pairs from Python and Java stack traces."""
        locations: list[tuple[str, int]] = []
        seen: set[tuple[str, int]] = set()

        # Python: File "src/requests/sessions.py", line 740, in send
        for file_path, line_str in re.findall(
            r'File\s+"([^"]+)",\s+line\s+(\d+)', error_text
        ):
            key = (file_path.strip(), int(line_str))
            if key not in seen:
                seen.add(key)
                locations.append(key)

        # Java: at com.example.Foo.bar(Foo.java:42)
        for file_name, line_str in re.findall(
            r'\(([A-Za-z0-9_.-]+\.java):(\d+)\)', error_text
        ):
            key = (file_name.strip(), int(line_str))
            if key not in seen:
                seen.add(key)
                locations.append(key)

        # Node.js / TypeScript: at fn (src/index.ts:42:10) or at src/index.ts:42:10
        for file_path, line_str in re.findall(
            r'(?:\bat\s+[^\n(]*?\(|at\s+)([A-Za-z0-9_./\\-]+\.(?:tsx?|jsx?|mjs|cjs)):(\d+)(?::\d+)?',
            error_text,
        ):
            key = (file_path.strip(), int(line_str))
            if key not in seen:
                seen.add(key)
                locations.append(key)

        return locations

    @staticmethod
    def _extract_search_terms(error_text: str) -> str:
        """Extract meaningful symbol names and error types from tracebacks or reports."""
        terms: list[str] = []

        # Find file basenames in tracebacks (e.g. File "src/requests/sessions.py", line 740)
        file_matches = re.findall(r'File\s+"[^"]*?([^/\\"]+\.(?:py|java|tsx?|jsx?|mjs|cjs))"', error_text)
        terms.extend(file_matches)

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
            "during", "handling", "module", "none", "true", "false", "self",
            "were", "found", "from", "with", "that", "this",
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


CodeRAGAssistant = RepoMINDAssistant
