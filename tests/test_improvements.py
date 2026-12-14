"""Unit tests for CodeRAG reliability and retrieval improvements."""

from types import SimpleNamespace
import numpy as np

from llm.llama_provider import LlamaProvider
from qa.assistant import CodeRAGAssistant
from retrieval.bm25_search import BM25CodeSearch
from vectordb.store import ChromaStore


class _FakeCollection:
    def __init__(self, rows=None):
        self.rows = rows or []
        self.upsert_batches = []

    def upsert(self, ids, documents, metadatas, embeddings):
        self.upsert_batches.append(len(ids))

    def get(self, include=None):
        return {
            "ids": [row["id"] for row in self.rows],
            "documents": [row["document"] for row in self.rows],
            "metadatas": [row["metadata"] for row in self.rows],
        }


def test_chroma_store_batches_large_upserts():
    store = object.__new__(ChromaStore)
    store.collection = _FakeCollection()

    chunks = [
        {
            "chunk_id": f"id_{i}",
            "code": f"def fn_{i}(): pass",
            "language": "python",
            "type": "function",
            "name": f"fn_{i}",
            "class_name": "",
            "file": "src/mod.py",
            "start_line": i + 1,
            "end_line": i + 1,
        }
        for i in range(5)
    ]
    embeddings = np.zeros((5, 4), dtype=np.float32)

    store.add_chunks(chunks, embeddings, batch_size=2)
    assert store.collection.upsert_batches == [2, 2, 1]


def test_bm25_matches_file_and_class_metadata():
    collection = _FakeCollection(
        rows=[
            {
                "id": "1",
                "document": "def send(self, request):\n    return request",
                "metadata": {
                    "file": "src/requests/adapters.py",
                    "class_name": "HTTPAdapter",
                    "name": "send",
                    "type": "method",
                },
            },
            {
                "id": "2",
                "document": "def format_date(val):\n    return str(val)",
                "metadata": {
                    "file": "src/requests/utils.py",
                    "class_name": "",
                    "name": "format_date",
                    "type": "function",
                },
            },
            {
                "id": "3",
                "document": "def parse_headers(lines):\n    return {}",
                "metadata": {
                    "file": "src/requests/models.py",
                    "class_name": "Response",
                    "name": "parse_headers",
                    "type": "method",
                },
            },
            {
                "id": "4",
                "document": "def merge_cookies(jar, cookies):\n    return jar",
                "metadata": {
                    "file": "src/requests/cookies.py",
                    "class_name": "",
                    "name": "merge_cookies",
                    "type": "function",
                },
            },
        ]
    )

    bm25 = BM25CodeSearch(collection)
    results = bm25.search("HTTPAdapter adapters.py", n_results=2)
    assert results
    assert results[0]["chunk_id"] == "1"


def test_llama_provider_truncates_and_budgets_context():
    provider = LlamaProvider(api_key="test-key")
    chunks = [
        {
            "code": "x" * 200,
            "match_type": "semantic",
            "metadata": {"file": "a.py", "start_line": 1, "end_line": 10, "name": "a", "type": "function"},
        },
        {
            "code": "y" * 200,
            "match_type": "semantic",
            "metadata": {"file": "b.py", "start_line": 1, "end_line": 10, "name": "b", "type": "function"},
        },
    ]

    prompt = provider._build_context_prompt(
        chunks,
        max_chunk_chars=50,
        max_context_chars=260,
    )
    assert "...[source excerpt truncated]..." in prompt
    assert "File: a.py" in prompt
    assert "File: b.py" not in prompt


def test_extract_search_terms_includes_traceback_file():
    tb = (
        'Traceback (most recent call last):\n'
        '  File "src/requests/sessions.py", line 740, in send\n'
        '    adapter = self.get_adapter(url=request.url)\n'
        'requests.exceptions.InvalidSchema: No connection adapters were found'
    )
    terms = CodeRAGAssistant._extract_search_terms(tb)
    assert "sessions.py" in terms
    assert "InvalidSchema" in terms
    assert "get_adapter" in terms


def test_single_word_pascal_case_symbol_matches_via_known_symbols():
    from retrieval.retriever import CodeRetriever

    retriever = object.__new__(CodeRetriever)
    retriever._known_symbols = {"Session", "send", "Request"}
    matched = retriever._match_indexed_symbols("How does Session handle cookies?")
    assert "Session" in matched


def test_retrieve_by_location_finds_narrowest_enclosing_chunk():
    from retrieval.retriever import CodeRetriever

    rows = [
        {
            "id": "cls",
            "document": "class Session:\n    def send(self): pass",
            "metadata": {
                "file": "src/requests/sessions.py",
                "name": "Session",
                "type": "class",
                "start_line": 100,
                "end_line": 800,
            },
        },
        {
            "id": "meth",
            "document": "def send(self): pass",
            "metadata": {
                "file": "src/requests/sessions.py",
                "name": "send",
                "type": "method",
                "start_line": 700,
                "end_line": 760,
            },
        },
    ]

    retriever = object.__new__(CodeRetriever)
    retriever.store = SimpleNamespace(collection=_FakeCollection(rows=rows))
    hits = retriever.retrieve_by_location("src/requests/sessions.py", 740)
    assert len(hits) == 2
    assert hits[0]["chunk_id"] == "meth"
    assert hits[1]["chunk_id"] == "cls"


def test_extract_stack_locations_python_and_java():
    tb = (
        'File "src/requests/sessions.py", line 740, in send\n'
        'at org.springframework.samples.petclinic.owner.OwnerController.showOwner(OwnerController.java:105)\n'
    )
    locs = CodeRAGAssistant._extract_stack_locations(tb)
    assert ("src/requests/sessions.py", 740) in locs
    assert ("OwnerController.java", 105) in locs
