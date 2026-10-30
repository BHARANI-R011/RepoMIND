"""CodeRAG Phase 1: ingest a GitHub repository and ask questions about it."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from urllib.parse import urlparse

from chunking.ast_chunker import chunk_repository
from embeddings.embedder import CodeEmbedder
from ingestion.github import clone_repository, list_code_files
from vectordb.store import ChromaStore


DATA_DIR = Path("data")
CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "code_chunks"
EMBED_BATCH_SIZE = 8  # Safer on a GPU with 4 GB VRAM.


def validate_github_url(repo_url: str) -> tuple[str, str]:
    """Accept a GitHub repository root URL and return (owner, repo)."""
    parsed = urlparse(repo_url.strip())
    if parsed.scheme not in {"https", "http"} or parsed.netloc.lower() not in {
        "github.com",
        "www.github.com",
    }:
        raise ValueError(
            "Enter a GitHub repository URL, e.g. https://github.com/psf/requests"
        )

    parts = [part for part in parsed.path.strip("/").split("/") if part]
    if len(parts) != 2:
        raise ValueError(
            "Use the repository root URL (owner/repository), not a file, branch, or folder URL."
        )

    owner = parts[0]
    repo = parts[1]
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not owner or not repo:
        raise ValueError("The GitHub URL must include both owner and repository name.")

    return owner, repo


def normalize_chunk_paths(chunks: list[dict], repo_path: str) -> None:
    """Make source citations relative to the repository root."""
    root = Path(repo_path).resolve()

    for chunk in chunks:
        candidate = chunk.get("relative_file") or chunk.get("file")
        if not candidate:
            continue

        candidate_path = Path(str(candidate))
        try:
            relative_path = candidate_path.resolve().relative_to(root)
            display_path = relative_path.as_posix()
        except (ValueError, OSError):
            # Keep a useful path if the parser provided a path outside the clone.
            display_path = candidate_path.as_posix()

        chunk["file"] = display_path
        chunk["relative_file"] = display_path


def index_repository(repo_path: str) -> int:
    """Chunk, embed and index the selected repository in the active collection."""
    print("\n[2/5] Finding Python and Java source files...")
    source_files = list_code_files(repo_path)
    print(f"[INFO] Python/Java files found: {len(source_files)}")
    if not source_files:
        raise RuntimeError(
            "No Python or Java files were found. Phase 1 currently indexes only .py and .java files."
        )

    print("\n[3/5] Parsing files and creating AST chunks...")
    started = time.perf_counter()
    chunks = chunk_repository(repo_path)
    normalize_chunk_paths(chunks, repo_path)
    print(
        f"[INFO] Created {len(chunks)} chunks in "
        f"{time.perf_counter() - started:.2f} seconds."
    )
    if not chunks:
        raise RuntimeError(
            "The source files were found, but no code chunks were produced by the parsers."
        )

    print("\n[4/5] Creating embeddings and indexing in ChromaDB...")
    embedder = None
    embeddings = None
    store = None
    try:
        embedder = CodeEmbedder()
        embeddings = embedder.embed_chunks(
            chunks,
            batch_size=EMBED_BATCH_SIZE,
        )

        # This Phase 1 MVP keeps one active repository index. Reset the
        # collection so questions cannot retrieve chunks from the previous repo.
        store = ChromaStore(
            persist_path=CHROMA_PATH,
            collection_name=COLLECTION_NAME,
            reset=True,
        )
        store.add_chunks(chunks, embeddings)
        count = store.count()
        print(f"[SUCCESS] Indexed {count} chunks in '{COLLECTION_NAME}'.")
        return count
    finally:
        # Free the embedding model and temporary arrays before loading Gemma.
        del embeddings
        del embedder
        del store
        del chunks
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                print("[INFO] Released temporary embedding GPU allocations.")
        except Exception as exc:
            print(f"[INFO] GPU cache cleanup skipped: {exc}")


def start_interactive_session() -> None:
    """Run interactive CodeRAG session powered by Meta Llama."""
    from qa.assistant import CodeRAGAssistant
    from llm.llama_provider import LlamaProvider

    provider = LlamaProvider()
    available, msg = provider.is_available()
    print("\n" + "=" * 68)
    print("CodeRAG AI Assistant — Powered by Meta Llama")
    print(f"Status: {msg}")
    print("=" * 68)

    assistant = CodeRAGAssistant(provider=provider)

    while True:
        print("\nModes:")
        print("  1. Ask a question about the repository")
        print("  2. Investigate a bug or traceback")
        print("  3. Exit")
        choice = input("\nSelect an option [1-3]: ").strip()

        if choice == "1":
            question = input("\nAsk question: ").strip()
            if not question:
                continue
            print("\n[Searching codebase & synthesizing answer with Meta Llama...]")
            res = assistant.ask(question)
            if res["success"]:
                print(f"\n[Answer from {res['model']} in {res['latency_ms']:.1f}ms]:\n")
                print(res["answer"])
                print("\n[Retrieved Evidence Sources]:")
                for idx, chunk in enumerate(res["retrieved_chunks"], start=1):
                    meta = chunk.get("metadata", {})
                    print(f"  {idx}. {meta.get('file')} (Lines {meta.get('start_line')}-{meta.get('end_line')}) -> {meta.get('name')}")
            else:
                print(f"\n[ERROR] {res.get('error')}")

        elif choice == "2":
            print("\nEnter/paste error message or traceback (press Enter, then type 'END' on a new line and press Enter):")
            lines = []
            while True:
                line = input()
                if line.strip() == "END":
                    break
                lines.append(line)
            report = "\n".join(lines).strip()
            if not report:
                continue
            print("\n[Diagnosing error with Meta Llama...]")
            res = assistant.investigate_bug(report)
            if res["success"]:
                print(f"\n[Diagnosis from {res['model']} in {res['latency_ms']:.1f}ms]:\n")
                print(res["diagnosis"])
                print("\n[Retrieved Evidence Sources]:")
                for idx, chunk in enumerate(res["retrieved_chunks"], start=1):
                    meta = chunk.get("metadata", {})
                    print(f"  {idx}. {meta.get('file')} (Lines {meta.get('start_line')}-{meta.get('end_line')}) -> {meta.get('name')}")
            else:
                print(f"\n[ERROR] {res.get('error')}")

        elif choice in {"3", "exit", "quit"}:
            print("\nGoodbye!")
            break


def main() -> None:
    print("=" * 68)
    print("CodeRAG — Repository Intelligence & Bug-Tracing Assistant")
    print("Meta AI Developer Hackathon Submission")
    print("=" * 68)
    print("Supported source files: Python (.py) and Java (.java)\n")

    repo_url = input("Enter GitHub repository URL (press Enter to use already-indexed repository): ").strip()
    if repo_url:
        try:
            owner, repo_name = validate_github_url(repo_url)
            output_dir = DATA_DIR / "repositories" / owner

            print("\n[1/5] Cloning/opening the GitHub repository...")
            repo_path = clone_repository(
                repo_url,
                output_dir=str(output_dir),
            )
            print(f"[SUCCESS] Repository path: {repo_path}")

            indexed_count = index_repository(repo_path)
            print(f"[SUCCESS] Repository indexing complete: {indexed_count} chunks.")
        except Exception as exc:
            print(f"\n[ERROR] {type(exc).__name__}: {exc}")
            return

    start_interactive_session()


if __name__ == "__main__":
    main()
