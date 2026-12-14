"""RepoMIND CLI: ingest GitHub repositories, ask questions, and diagnose bugs."""

from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

from chunking.ast_chunker import chunk_repository
from embeddings.embedder import CodeEmbedder
from ingestion.github import clone_repository, collection_name_for_repo, list_code_files
from vectordb.store import ChromaStore

load_dotenv()


DATA_DIR = Path("data")
CHROMA_PATH = os.getenv("CHROMA_PATH", "data/chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "code_chunks")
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
            display_path = candidate_path.as_posix()

        chunk["file"] = display_path
        chunk["relative_file"] = display_path


def index_repository(
    repo_path: str,
    collection_name: str = COLLECTION_NAME,
    keep_embedder: bool = False,
    incremental: bool = True,
) -> tuple[int, CodeEmbedder | None]:
    """Chunk, embed and index the selected repository in a dedicated collection."""
    print("\n[2/5] Finding supported source, doc, and config files...")
    source_files = list_code_files(repo_path)
    print(f"[INFO] Supported files found: {len(source_files)}")
    if not source_files:
        raise RuntimeError(
            "No supported files (.py, .java, .ts, .tsx, .js, .jsx, .md, .toml, .yaml, .yml, .properties, .xml) were found."
        )

    print("\n[3/5] Parsing files and creating AST/text chunks...")
    started = time.perf_counter()
    chunks = chunk_repository(repo_path)
    normalize_chunk_paths(chunks, repo_path)
    print(
        f"[INFO] Created {len(chunks)} chunks in "
        f"{time.perf_counter() - started:.2f} seconds."
    )
    if not chunks:
        raise RuntimeError(
            "Source files were found, but no chunks were produced by the parsers."
        )

    print("\n[4/5] Creating embeddings and indexing in ChromaDB...")
    embedder = None
    embeddings = None
    store = None
    try:
        store = ChromaStore(
            persist_path=CHROMA_PATH,
            collection_name=collection_name,
            reset=not incremental,
        )

        if incremental:
            to_upsert, stale_ids = store.plan_incremental_sync(chunks)
            if stale_ids:
                store.delete_ids(stale_ids)
            unchanged = len(chunks) - len(to_upsert)
            print(
                f"[INFO] Incremental sync: {len(to_upsert)} changed/new, "
                f"{unchanged} unchanged, {len(stale_ids)} stale removed."
            )
        else:
            to_upsert = chunks

        if to_upsert:
            embedder = CodeEmbedder()
            embeddings = embedder.embed_chunks(
                to_upsert,
                batch_size=EMBED_BATCH_SIZE,
            )
            store.add_chunks(to_upsert, embeddings)

        count = store.count()
        print(f"[SUCCESS] Indexed {count} chunks in '{collection_name}'.")
        return count, (embedder if keep_embedder else None)
    finally:
        del embeddings
        del store
        del chunks
        if not keep_embedder:
            del embedder
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass


def _print_citations(res: dict) -> None:
    citations = res.get("verified_citations") or []
    if citations:
        print("\n[Citation Verification]:")
        for cit in citations:
            status = "VERIFIED" if cit["verified"] else "UNVERIFIED"
            span = f":L{cit['start_line']}" if cit.get("start_line") else ""
            if cit.get("end_line") and cit.get("end_line") != cit.get("start_line"):
                span += f"-{cit['end_line']}"
            print(f"  [{status}] {cit['file']}{span}")

    print("\n[Retrieved Evidence Sources]:")
    for idx, chunk in enumerate(res.get("retrieved_chunks") or [], start=1):
        meta = chunk.get("metadata", {})
        print(
            f"  {idx}. {meta.get('file')} "
            f"(Lines {meta.get('start_line')}-{meta.get('end_line')}) -> {meta.get('name')}"
        )


def start_interactive_session(
    collection_name: str = COLLECTION_NAME,
    embedder: CodeEmbedder | None = None,
) -> None:
    """Run interactive RepoMIND session with Cloud or Local LLM."""
    from llm.llm_manager import LLMManager
    from qa.assistant import CodeRAGAssistant

    manager = LLMManager()
    config, provider = manager.ensure_configured(interactive=True)
    _, msg = provider.is_available()

    print("\n" + "=" * 68)
    print(f"RepoMIND AI Assistant — Collection: {collection_name}")
    print(f"LLM Mode: {config.provider_type.upper()} | {msg}")
    print("=" * 68)

    assistant = CodeRAGAssistant(
        provider=provider,
        chroma_path=CHROMA_PATH,
        collection_name=collection_name,
        embedder=embedder,
    )

    while True:
        print("\nModes:")
        print("  1. Ask a question about the repository")
        print("  2. Investigate a bug or traceback")
        print("  3. Clear conversation history")
        print("  4. Settings (Switch Cloud / Local LLM)")
        print("  5. Exit")
        choice = input("\nSelect an option [1-5]: ").strip()

        if choice == "1":
            question = input("\nAsk question: ").strip()
            if not question:
                continue
            print("\n[Searching codebase & synthesizing answer...]")
            res = assistant.ask(question)
            if res["success"]:
                print(f"\n[Answer from {res['model']} in {res['latency_ms']:.1f}ms]:\n")
                print(res["answer"])
                _print_citations(res)
            else:
                print(f"\n[ERROR] {res.get('error')}")

        elif choice == "2":
            print("\nEnter/paste error message or traceback (type 'END' on a new line to submit):")
            lines = []
            while True:
                line = input()
                if line.strip() == "END":
                    break
                lines.append(line)
            report = "\n".join(lines).strip()
            if not report:
                continue
            print("\n[Diagnosing error...]")
            res = assistant.investigate_bug(report)
            if res["success"]:
                print(f"\n[Diagnosis from {res['model']} in {res['latency_ms']:.1f}ms]:\n")
                print(res["diagnosis"])
                _print_citations(res)
            else:
                print(f"\n[ERROR] {res.get('error')}")

        elif choice == "3":
            assistant.clear_history()
            print("[INFO] Conversation history cleared.")

        elif choice == "4":
            config = manager.run_setup_wizard()
            provider = manager.build_provider(config)
            assistant.provider = provider
            assistant.clear_history()
            _, new_msg = provider.is_available()
            print(f"\n[INFO] Switched LLM Mode to {config.provider_type.upper()}: {new_msg}")

        elif choice in {"5", "exit", "quit"}:
            print("\nGoodbye!")
            break


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="repomind",
        description="RepoMIND — Repository Intelligence & Bug-Tracing Assistant",
    )
    sub = parser.add_subparsers(dest="command")

    idx_p = sub.add_parser("index", help="Clone and index a GitHub repository.")
    idx_p.add_argument("repo_url", help="GitHub repository root URL (https://github.com/owner/repo)")
    idx_p.add_argument("--refresh", action="store_true", help="Pull latest changes if already cloned.")
    idx_p.add_argument("--full-reindex", action="store_true", help="Rebuild collection from scratch instead of incremental sync.")
    idx_p.add_argument("--collection", default=None, help="Override Chroma collection name.")

    ask_p = sub.add_parser("ask", help="Ask a question against an indexed collection.")
    ask_p.add_argument("question", help="Question about the codebase.")
    ask_p.add_argument("--collection", default=None, help="Chroma collection name.")
    ask_p.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve.")

    dbg_p = sub.add_parser("debug", help="Investigate a traceback or error message.")
    dbg_p.add_argument("--traceback", required=True, help="Traceback text or path to a log file.")
    dbg_p.add_argument("--collection", default=None, help="Chroma collection name.")
    dbg_p.add_argument("--top-k", type=int, default=6, help="Number of chunks to retrieve.")

    sub.add_parser("repos", help="List indexed Chroma collections.")
    sub.add_parser("setup", help="Run interactive Cloud/Local LLM setup wizard.")
    return parser


def _resolve_collection(requested: str | None) -> str:
    if requested:
        return requested
    available = ChromaStore.list_collections(CHROMA_PATH)
    if available and COLLECTION_NAME not in available:
        return available[0]
    return COLLECTION_NAME


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "setup":
        from llm.llm_manager import LLMManager

        LLMManager().run_setup_wizard()
        return 0

    if args.command == "repos":
        collections = ChromaStore.list_collections(CHROMA_PATH)
        if not collections:
            print("No indexed collections found.")
        else:
            print("Indexed Chroma collections:")
            for name in collections:
                print(f"  - {name}")
        return 0

    if args.command == "index":
        owner, repo_name = validate_github_url(args.repo_url)
        col_name = args.collection or collection_name_for_repo(owner, repo_name)
        repo_path = clone_repository(
            args.repo_url,
            output_dir=str(DATA_DIR / "repositories" / owner),
            refresh=args.refresh,
        )
        index_repository(repo_path, collection_name=col_name, incremental=not args.full_reindex)
        return 0

    if args.command == "ask":
        from llm.llm_manager import LLMManager
        from qa.assistant import CodeRAGAssistant

        _, provider = LLMManager().ensure_configured(interactive=False)
        assistant = CodeRAGAssistant(
            provider=provider,
            chroma_path=CHROMA_PATH,
            collection_name=_resolve_collection(args.collection),
        )
        res = assistant.ask(args.question, n_results=args.top_k)
        if res["success"]:
            print(res["answer"])
            _print_citations(res)
            return 0
        print(f"[ERROR] {res.get('error')}")
        return 1

    if args.command == "debug":
        from llm.llm_manager import LLMManager
        from qa.assistant import CodeRAGAssistant

        tb_path = Path(args.traceback)
        report = tb_path.read_text(encoding="utf-8", errors="replace") if tb_path.is_file() else args.traceback
        _, provider = LLMManager().ensure_configured(interactive=False)
        assistant = CodeRAGAssistant(
            provider=provider,
            chroma_path=CHROMA_PATH,
            collection_name=_resolve_collection(args.collection),
        )
        res = assistant.investigate_bug(report, n_results=args.top_k)
        if res["success"]:
            print(res["diagnosis"])
            _print_citations(res)
            return 0
        print(f"[ERROR] {res.get('error')}")
        return 1

    # Interactive fallback when invoked without subcommands
    print("=" * 68)
    print("RepoMIND — Repository Intelligence & Bug-Tracing Assistant")
    print("=" * 68)
    print("Supported files: .py, .java, .ts, .tsx, .js, .jsx, .md, .toml, .yaml, .properties, .xml\n")

    active_collection = COLLECTION_NAME
    reused_embedder = None

    repo_url = input("Enter GitHub repository URL (press Enter to use already-indexed repository): ").strip()
    if repo_url:
        try:
            owner, repo_name = validate_github_url(repo_url)
            active_collection = collection_name_for_repo(owner, repo_name)
            output_dir = DATA_DIR / "repositories" / owner

            print("\n[1/5] Cloning/opening the GitHub repository...")
            repo_path = clone_repository(repo_url, output_dir=str(output_dir), refresh=True)
            print(f"[SUCCESS] Repository path: {repo_path}")

            indexed_count, reused_embedder = index_repository(
                repo_path,
                collection_name=active_collection,
                keep_embedder=True,
            )
            print(f"[SUCCESS] Repository indexing complete: {indexed_count} chunks.")
        except Exception as exc:
            print(f"\n[ERROR] {type(exc).__name__}: {exc}")
            return 1
    else:
        available = ChromaStore.list_collections(CHROMA_PATH)
        if available and active_collection not in available:
            active_collection = available[0]

    start_interactive_session(collection_name=active_collection, embedder=reused_embedder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
