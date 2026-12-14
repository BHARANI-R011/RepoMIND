"""Automated retrieval and QA benchmark for RepoMIND."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_DATASET_PATH = Path(__file__).with_name("golden_dataset.json")


def load_dataset(
    path: str | Path = DEFAULT_DATASET_PATH,
    repo: str | None = None,
) -> list[dict[str, Any]]:
    """Load golden evaluation cases, optionally filtered by repository name."""
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    if repo:
        cases = [case for case in cases if case.get("repo") == repo]
    return cases


def _file_matches(retrieved_file: str, expected_file: str) -> bool:
    norm_ret = retrieved_file.replace("\\", "/").lstrip("./")
    norm_exp = expected_file.replace("\\", "/").lstrip("./")
    return (
        norm_ret == norm_exp
        or norm_ret.endswith("/" + norm_exp)
        or norm_exp.endswith("/" + norm_ret)
    )


def compute_recall_at_k(
    retrieved_chunks: list[dict[str, Any]],
    expected_files: list[str],
    k: int = 5,
) -> float:
    """Fraction of expected files appearing in the top-k retrieved chunks."""
    if not expected_files:
        return 1.0
    top_files = [
        str((chunk.get("metadata") or {}).get("file") or "")
        for chunk in retrieved_chunks[:k]
    ]
    hits = sum(
        1
        for exp in expected_files
        if any(_file_matches(ret_file, exp) for ret_file in top_files if ret_file)
    )
    return hits / len(expected_files)


def compute_mrr(
    retrieved_chunks: list[dict[str, Any]],
    expected_files: list[str],
) -> float:
    """Reciprocal rank of the first retrieved chunk matching any expected file."""
    if not expected_files:
        return 1.0
    for rank, chunk in enumerate(retrieved_chunks, start=1):
        ret_file = str((chunk.get("metadata") or {}).get("file") or "")
        if ret_file and any(_file_matches(ret_file, exp) for exp in expected_files):
            return 1.0 / rank
    return 0.0


def compute_symbol_hit_rate(
    retrieved_chunks: list[dict[str, Any]],
    expected_symbols: list[str],
) -> float:
    """Return 1.0 if any expected symbol appears in retrieved chunk metadata, else 0.0."""
    if not expected_symbols:
        return 1.0
    expected_set = set(expected_symbols)
    for chunk in retrieved_chunks:
        meta = chunk.get("metadata") or {}
        if meta.get("name") in expected_set or meta.get("class_name") in expected_set:
            return 1.0
    return 0.0


def compute_citation_validity(verified_citations: list[dict[str, Any]]) -> float:
    """Fraction of emitted citations verified against retrieved chunks."""
    if not verified_citations:
        return 1.0
    valid = sum(1 for item in verified_citations if item.get("verified"))
    return valid / len(verified_citations)


def evaluate_retrieval(
    retriever: Any,
    cases: list[dict[str, Any]],
    k: int = 5,
) -> dict[str, Any]:
    """Run retrieval-only evaluation across golden cases."""
    per_case: list[dict[str, Any]] = []
    for case in cases:
        chunks = retriever.retrieve(case["query"], n_results=k)
        recall = compute_recall_at_k(chunks, case.get("expected_files", []), k=k)
        mrr = compute_mrr(chunks, case.get("expected_files", []))
        sym_hit = compute_symbol_hit_rate(chunks, case.get("expected_symbols", []))
        per_case.append({
            "id": case["id"],
            "repo": case.get("repo", ""),
            "kind": case.get("kind", "qa"),
            "recall_at_k": recall,
            "mrr": mrr,
            "symbol_hit": sym_hit,
            "retrieved_count": len(chunks),
        })

    n = max(1, len(per_case))
    return {
        "total_cases": len(per_case),
        "k": k,
        "recall_at_k": sum(c["recall_at_k"] for c in per_case) / n,
        "mrr": sum(c["mrr"] for c in per_case) / n,
        "symbol_hit_rate": sum(c["symbol_hit"] for c in per_case) / n,
        "cases": per_case,
    }


def evaluate_qa(
    assistant: Any,
    cases: list[dict[str, Any]],
    k: int = 5,
) -> dict[str, Any]:
    """Run end-to-end QA and bug-tracing evaluation including citation validity."""
    per_case: list[dict[str, Any]] = []
    for case in cases:
        if hasattr(assistant, "clear_history"):
            assistant.clear_history()
        if case.get("kind") == "bug":
            res = assistant.investigate_bug(case["query"], n_results=k)
        else:
            res = assistant.ask(case["query"], n_results=k)

        chunks = res.get("retrieved_chunks") or []
        citations = res.get("verified_citations") or []
        per_case.append({
            "id": case["id"],
            "repo": case.get("repo", ""),
            "kind": case.get("kind", "qa"),
            "success": bool(res.get("success")),
            "recall_at_k": compute_recall_at_k(chunks, case.get("expected_files", []), k=k),
            "mrr": compute_mrr(chunks, case.get("expected_files", [])),
            "symbol_hit": compute_symbol_hit_rate(chunks, case.get("expected_symbols", [])),
            "citation_validity": compute_citation_validity(citations),
            "citation_presence": 1.0 if citations else 0.0,
            "latency_ms": float(res.get("latency_ms") or 0.0),
        })

    n = max(1, len(per_case))
    return {
        "total_cases": len(per_case),
        "k": k,
        "recall_at_k": sum(c["recall_at_k"] for c in per_case) / n,
        "mrr": sum(c["mrr"] for c in per_case) / n,
        "symbol_hit_rate": sum(c["symbol_hit"] for c in per_case) / n,
        "citation_validity": sum(c["citation_validity"] for c in per_case) / n,
        "citation_presence": sum(c["citation_presence"] for c in per_case) / n,
        "avg_latency_ms": sum(c["latency_ms"] for c in per_case) / n,
        "cases": per_case,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run RepoMIND golden evaluation benchmark.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="Path to golden JSON dataset.")
    parser.add_argument("--repo", default=None, help="Filter cases by repo ('requests' or 'spring-petclinic').")
    parser.add_argument("--collection", default="code_chunks", help="Chroma collection name.")
    parser.add_argument("--chroma-path", default="data/chroma_db", help="ChromaDB persistence directory.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-K retrieval depth.")
    parser.add_argument("--with-llm", action="store_true", help="Also run LLM QA/bug evaluation & citation check.")
    parser.add_argument("--output", default=None, help="Optional JSON path to save detailed results.")
    args = parser.parse_args(argv)

    cases = load_dataset(args.dataset, repo=args.repo)
    if not cases:
        print("No evaluation cases matched.")
        return 1

    if args.with_llm:
        from qa.assistant import CodeRAGAssistant

        assistant = CodeRAGAssistant(chroma_path=args.chroma_path, collection_name=args.collection)
        summary = evaluate_qa(assistant, cases, k=args.top_k)
    else:
        from retrieval.retriever import CodeRetriever

        retriever = CodeRetriever(chroma_path=args.chroma_path, collection_name=args.collection)
        summary = evaluate_retrieval(retriever, cases, k=args.top_k)

    print(f"\n=== RepoMIND Evaluation ({summary['total_cases']} cases, top-{summary['k']}) ===")
    print(f"Recall@{summary['k']}:     {summary['recall_at_k']:.3f}")
    print(f"MRR:          {summary['mrr']:.3f}")
    print(f"Symbol Hit:   {summary['symbol_hit_rate']:.3f}")
    if "citation_validity" in summary:
        print(f"Citation Val: {summary['citation_validity']:.3f}")
        print(f"Avg Latency:  {summary['avg_latency_ms']:.1f} ms")

    if args.output:
        Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved detailed results to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

