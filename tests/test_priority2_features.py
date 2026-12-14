"""Unit tests for Priority 2 multi-repo, QA history/citations, and CLI features."""

from pathlib import Path

from ingestion.github import collection_name_for_repo
from main import build_parser, validate_github_url
from qa.assistant import CodeRAGAssistant
from vectordb.store import ChromaStore


class _StubRetriever:
    def retrieve(self, query: str, n_results: int = 5):
        return [
            {
                "chunk_id": "c1",
                "code": "def mount(prefix, adapter): pass",
                "metadata": {
                    "file": "src/requests/sessions.py",
                    "start_line": 700,
                    "end_line": 730,
                    "name": "mount",
                    "type": "method",
                },
            }
        ]


class _HistoryAwareProvider:
    def __init__(self):
        self.recorded_histories = []

    def is_available(self):
        return True, "Configured"

    def generate_answer(self, question, retrieved_chunks, temperature=0.1, history=None):
        self.recorded_histories.append(list(history) if history else [])
        return {
            "success": True,
            "answer": (
                "See [src/requests/sessions.py:L710-720] and "
                "[src/requests/fake.py:L999]."
            ),
            "model": "llama-3.3-70b-versatile",
            "latency_ms": 50.0,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "error": None,
        }

    def investigate_bug(self, error_report, retrieved_chunks, temperature=0.1):
        return self.generate_answer(error_report, retrieved_chunks, temperature)


def test_collection_name_for_repo_sanitization():
    assert collection_name_for_repo("psf", "requests") == "psf__requests"
    long_name = collection_name_for_repo("org-name.test", "very-long-" * 10)
    assert 3 <= len(long_name) <= 63
    assert "." not in long_name


def test_list_collections_handles_missing_dir(tmp_path: Path):
    assert ChromaStore.list_collections(str(tmp_path / "nonexistent")) == []


def test_assistant_sliding_window_history_and_citation_verification():
    provider = _HistoryAwareProvider()
    assistant = CodeRAGAssistant(
        retriever=_StubRetriever(),
        provider=provider,
        max_history_turns=1,
    )

    res1 = assistant.ask("First question")
    assert res1["success"]
    assert provider.recorded_histories[0] == []

    # Citation verification checks file + line span against retrieved_chunks
    citations = {c["file"]: c["verified"] for c in res1["verified_citations"]}
    assert citations["src/requests/sessions.py"] is True
    assert citations["src/requests/fake.py"] is False

    assistant.ask("Follow-up question")
    assert len(provider.recorded_histories[1]) == 2
    assert provider.recorded_histories[1][0]["content"] == "First question"

    assistant.ask("Third question")
    # Sliding window of 1 turn keeps only the most recent turn (2 messages)
    assert len(provider.recorded_histories[2]) == 2
    assert provider.recorded_histories[2][0]["content"] == "Follow-up question"

    assistant.clear_history()
    assert assistant.history == []


def test_cli_subcommands_parse_correctly():
    parser = build_parser()

    idx_args = parser.parse_args(["index", "https://github.com/psf/requests", "--refresh"])
    assert idx_args.command == "index"
    assert idx_args.refresh is True

    ask_args = parser.parse_args(["ask", "How does Session work?", "--collection", "psf__requests", "--top-k", "4"])
    assert ask_args.command == "ask"
    assert ask_args.collection == "psf__requests"
    assert ask_args.top_k == 4

    dbg_args = parser.parse_args(["debug", "--traceback", "ValueError: bad"])
    assert dbg_args.command == "debug"
    assert dbg_args.traceback == "ValueError: bad"

    repos_args = parser.parse_args(["repos"])
    assert repos_args.command == "repos"

    assert validate_github_url("https://github.com/psf/requests.git") == ("psf", "requests")

