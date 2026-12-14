"""Unit tests for the CodeRAG golden evaluation benchmark."""

from eval.benchmark import (
    compute_citation_validity,
    compute_mrr,
    compute_recall_at_k,
    compute_symbol_hit_rate,
    evaluate_qa,
    evaluate_retrieval,
    load_dataset,
)


def test_golden_dataset_covers_requests_and_spring_petclinic():
    all_cases = load_dataset()
    assert len(all_cases) >= 20
    req_cases = load_dataset(repo="requests")
    pet_cases = load_dataset(repo="spring-petclinic")
    assert len(req_cases) >= 10
    assert len(pet_cases) >= 10
    for case in all_cases:
        assert case["id"]
        assert case["query"]
        assert case["expected_files"]
        assert case["expected_symbols"]


def test_retrieval_and_citation_metrics():
    chunks = [
        {"metadata": {"file": "src/requests/utils.py", "name": "helper", "class_name": ""}},
        {"metadata": {"file": "src/requests/adapters.py", "name": "send", "class_name": "HTTPAdapter"}},
    ]
    assert compute_recall_at_k(chunks, ["src/requests/adapters.py"], k=5) == 1.0
    assert compute_recall_at_k(chunks, ["src/requests/adapters.py", "src/requests/auth.py"], k=5) == 0.5
    assert compute_mrr(chunks, ["src/requests/adapters.py"]) == 0.5
    assert compute_symbol_hit_rate(chunks, ["HTTPAdapter"]) == 1.0
    assert compute_symbol_hit_rate(chunks, ["MissingSymbol"]) == 0.0
    assert compute_citation_validity([{"verified": True}, {"verified": False}]) == 0.5
    assert compute_citation_validity([]) == 1.0


class _FakeEvalRetriever:
    def retrieve(self, query: str, n_results: int = 5):
        return [
            {
                "chunk_id": "1",
                "code": "class HTTPAdapter: pass",
                "metadata": {
                    "file": "src/requests/adapters.py",
                    "name": "HTTPAdapter",
                    "class_name": "HTTPAdapter",
                    "start_line": 1,
                    "end_line": 10,
                },
            }
        ]


class _FakeEvalAssistant:
    def ask(self, query: str, n_results: int = 5):
        return {
            "success": True,
            "retrieved_chunks": _FakeEvalRetriever().retrieve(query, n_results),
            "verified_citations": [{"file": "src/requests/adapters.py", "verified": True}],
            "latency_ms": 25.0,
        }

    def investigate_bug(self, query: str, n_results: int = 5):
        return self.ask(query, n_results)


def test_evaluate_retrieval_and_qa_end_to_end():
    cases = [
        {
            "id": "t-1",
            "repo": "requests",
            "kind": "qa",
            "query": "Explain HTTPAdapter",
            "expected_files": ["src/requests/adapters.py"],
            "expected_symbols": ["HTTPAdapter"],
        },
        {
            "id": "t-2",
            "repo": "requests",
            "kind": "bug",
            "query": "ConnectionError in adapters.py",
            "expected_files": ["src/requests/adapters.py"],
            "expected_symbols": ["HTTPAdapter"],
        },
    ]

    ret_summary = evaluate_retrieval(_FakeEvalRetriever(), cases, k=5)
    assert ret_summary["total_cases"] == 2
    assert ret_summary["recall_at_k"] == 1.0
    assert ret_summary["mrr"] == 1.0
    assert ret_summary["symbol_hit_rate"] == 1.0

    qa_summary = evaluate_qa(_FakeEvalAssistant(), cases, k=5)
    assert qa_summary["citation_validity"] == 1.0
    assert qa_summary["avg_latency_ms"] == 25.0

