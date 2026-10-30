from types import SimpleNamespace

import numpy as np
import pytest

from retrieval.retriever import CodeRetriever


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("getThing", ["getThing"]),
        ("HTTPDigestAuth", ["HTTPDigestAuth"]),
        ("handle_401", ["handle_401"]),
        (
            "Please explain how this function works and where it is defined",
            [],
        ),
        (
            "Explain HTTPDigestAuth and handle_401, then call getThing",
            ["HTTPDigestAuth", "handle_401", "getThing"],
        ),
    ],
)
def test_symbol_candidates(query, expected):
    assert CodeRetriever._symbol_candidates(query) == expected


class FakeEncoder:
    def encode(self, *args, **kwargs):
        return np.zeros((1, 3), dtype=np.float32)


class FakeCollection:
    def __init__(self, records):
        self.records = records

    def get(self, where, include):
        matches = [
            row for row in self.records
            if all(row["metadata"].get(key) == value for key, value in where.items())
        ]
        return {
            "ids": [row["id"] for row in matches],
            "documents": [row["document"] for row in matches],
            "metadatas": [row["metadata"] for row in matches],
        }


class FakeStore:
    def __init__(self, records):
        self.records = records
        self.collection = FakeCollection(records)

    def search(self, query_embedding, n_results):
        # A semantic result that should rank behind the exact symbol result.
        row = next(row for row in self.records if row["id"] == "semantic")
        return {
            "ids": [[row["id"]]],
            "documents": [[row["document"]]],
            "metadatas": [[row["metadata"]]],
            "distances": [[0.15]],
        }


def make_record(chunk_id, name, chunk_type, class_name=None, file="src/example.py"):
    return {
        "id": chunk_id,
        "document": f"# source for {name}",
        "metadata": {
            "name": name,
            "type": chunk_type,
            "class_name": class_name or "",
            "file": file,
            "language": "python",
            "start_line": 10,
            "end_line": 20,
        },
    }


@pytest.mark.parametrize(
    ("query", "symbol"),
    [
        ("getThing", "getThing"),
        ("HTTPDigestAuth", "HTTPDigestAuth"),
        ("handle_401", "handle_401"),
    ],
)
def test_recognized_symbols_get_exact_metadata_match(query, symbol):
    records = [
        make_record("getThing", "getThing", "function"),
        make_record("HTTPDigestAuth", "HTTPDigestAuth", "class"),
        make_record("handle_401", "handle_401", "method", "HTTPDigestAuth"),
        make_record("semantic", "semantically_related", "function"),
    ]

    retriever = object.__new__(CodeRetriever)
    retriever.embedder = SimpleNamespace(model=FakeEncoder())
    retriever.store = FakeStore(records)

    results = retriever.retrieve(query, n_results=4)

    assert results
    assert results[0]["metadata"]["name"] == symbol
    assert results[0]["match_type"] == "exact_symbol"


def test_natural_language_does_not_create_false_exact_symbol_candidates():
    query = "Please explain how this function works and where it is defined"
    assert CodeRetriever._symbol_candidates(query) == []

    records = [
        make_record("semantic", "semantically_related", "function"),
    ]
    retriever = object.__new__(CodeRetriever)
    retriever.embedder = SimpleNamespace(model=FakeEncoder())
    retriever.store = FakeStore(records)

    results = retriever.retrieve(query, n_results=1)
    assert len(results) == 1
    assert results[0]["match_type"] == "semantic"
