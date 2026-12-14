from types import SimpleNamespace

import numpy as np

from retrieval.retriever import CodeRetriever


class FakeEncoder:
    def encode(self, *args, **kwargs):
        return np.zeros((1, 3), dtype=np.float32)


class FakeCollection:
    def __init__(self, rows):
        self.rows = rows

    def get(self, where, include):
        matched = [row for row in self.rows if all(row["metadata"].get(k) == v for k, v in where.items())]
        return {
            "ids": [row["id"] for row in matched],
            "documents": [row["document"] for row in matched],
            "metadatas": [row["metadata"] for row in matched],
        }


class FakeStore:
    def __init__(self, rows, semantic_order):
        self.rows = rows
        self.semantic_order = semantic_order
        self.collection = FakeCollection(rows)

    def search(self, query_embedding, n_results):
        by_id = {row["id"]: row for row in self.rows}
        ordered = [by_id[item_id] for item_id in self.semantic_order if item_id in by_id][:n_results]
        return {
            "ids": [[row["id"] for row in ordered]],
            "documents": [[row["document"] for row in ordered]],
            "metadatas": [[row["metadata"] for row in ordered]],
            "distances": [[0.1 + i * 0.05 for i in range(len(ordered))]],
        }


def record(chunk_id, name, chunk_type, class_name="", file="src/example.py"):
    return {
        "id": chunk_id,
        "document": f"source for {name}",
        "metadata": {
            "name": name,
            "type": chunk_type,
            "class_name": class_name,
            "file": file,
            "language": "python",
            "start_line": 10,
            "end_line": 30,
        },
    }


def make_retriever(rows, semantic_order):
    retriever = object.__new__(CodeRetriever)
    retriever.embedder = SimpleNamespace(model=FakeEncoder())
    retriever.store = FakeStore(rows, semantic_order)
    return retriever


def test_hybrid_ranking_balances_exact_related_and_semantic_results():
    rows = [
        record("class", "HTTPDigestAuth", "class"),
        record("related_handle", "handle_401", "method", "HTTPDigestAuth"),
        record("related_build", "build_digest_header", "method", "HTTPDigestAuth"),
        record("related_call", "__call__", "method", "HTTPDigestAuth"),
        record("related_state", "init_per_thread_state", "method", "HTTPDigestAuth"),
        record("related_helper", "hash_helper", "method", "HTTPDigestAuth"),
        record("semantic_auth", "digest_authentication_tests", "function", file="tests/test_auth.py"),
        record("semantic_request", "send_request", "function", file="src/client.py"),
        record("semantic_noise", "unrelated_formatter", "function", file="src/formatting.py"),
    ]
    retriever = make_retriever(
        rows,
        semantic_order=["semantic_auth", "related_handle", "semantic_request", "semantic_noise"],
    )

    results = retriever.retrieve(
        "Explain HTTPDigestAuth authentication flow",
        n_results=6,
    )

    assert len(results) == 6
    assert results[0]["metadata"]["name"] == "HTTPDigestAuth"
    assert results[0]["match_type"] == "exact_symbol"
    assert any(r["match_type"] == "related_class_member" for r in results)
    assert any(r["match_type"] == "semantic" for r in results)
    assert len({r["chunk_id"] for r in results}) == len(results)

    # With a large related-method pool, semantic evidence must still receive slots.
    assert sum(r["match_type"] == "semantic" for r in results) >= 2
    assert sum(r["match_type"] == "related_class_member" for r in results) >= 2


def test_exact_method_stays_first_and_semantic_results_fill_remaining_slots():
    rows = [
        record("exact", "handle_401", "method", "HTTPDigestAuth"),
        record("related", "build_digest_header", "method", "HTTPDigestAuth"),
        record("semantic1", "response_handler", "function"),
        record("semantic2", "retry_authentication", "function"),
    ]
    retriever = make_retriever(rows, semantic_order=["semantic1", "semantic2", "related"])

    results = retriever.retrieve("Explain handle_401", n_results=3)

    assert results[0]["metadata"]["name"] == "handle_401"
    assert results[0]["match_type"] == "exact_symbol"
    assert any(r["match_type"] == "semantic" for r in results)
    assert len(results) == 3


def test_non_test_query_deprioritizes_bench_and_tests_paths():
    rows = [
        record("bench_hit", "bench_runner", "function", file="bench/m2/eval.mjs"),
        record("test_hit", "test_store", "function", file="tests/store.test.mjs"),
        record("src_hit", "registerTools", "function", file="src/server.ts"),
    ]
    retriever = make_retriever(rows, semantic_order=["bench_hit", "test_hit", "src_hit"])

    results = retriever.retrieve("How does server register tools?", n_results=3)
    assert results[0]["metadata"]["file"] == "src/server.ts"

    # When query explicitly asks about tests/bench, preserve semantic order.
    bench_results = retriever.retrieve("How does bench runner work?", n_results=3)
    assert bench_results[0]["metadata"]["file"] == "bench/m2/eval.mjs"
