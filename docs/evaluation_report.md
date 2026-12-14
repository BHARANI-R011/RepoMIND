# CodeRAG Project Evaluation & Status Report

**Last Updated:** 2026-12-11  
**Test Suite Status:** **57 / 57 Passing** (`.\.venv\Scripts\python.exe -m pytest -v`)

---

## 1. Executive Summary

**CodeRAG** is a local-first Repository Intelligence & Bug-Tracing Assistant for Python and Java codebases. It combines AST-based code chunking, sliding-window dense embeddings, BM25 keyword search, Reciprocal Rank Fusion (RRF), cross-encoder reranking, and LLM-powered Q&A / bug diagnosis.

| Area | Status | Notes |
| --- | --- | --- |
| **Core Pipeline** | Working | GitHub clone -> AST chunking -> MiniLM embeddings -> ChromaDB -> Hybrid Retrieval -> Meta Llama / Gemma 4 |
| **Test Suite** | **57 / 57 Passing** | Restored from 25/31 passing + added 26 unit tests covering retrieval, reliability, parsing, multi-repo/UI, eval, LLM setup wizard, and bug fixes |
| **Repo Hygiene** | Cleaned | Removed 9 obsolete/ad-hoc scripts and empty `offload/` directory; scoped `pytest` via `pyproject.toml`; added `README.md` & `PROJECT_GUIDE.txt` |
| **Production Readiness** | Ready | Cloud & Local LLM setup wizard, hardware detection, model downloader, CLI, Streamlit UI, and golden eval benchmark all verified |

---

## 2. Completed Improvements & Fixes

1. **Removed Unwanted Files**:
   - Deleted `test_retrieval_quality.py` (0-byte file), `qa/qa_engine_fp16_backup.py`, `qa/gemma4_test.py`, `offload/`, and 6 unguarded root-level scripts (`run_bm25_check.py`, `test_bm25_filter.py`, `test_full_retrieval.py`, `test_hybrid_metadata_filter.py`, `test_metadata_filter.py`, `test_reranker.py`).
2. **Stabilized Hybrid Retrieval & Reranking**:
   - [`retrieval/retriever.py`](retrieval/retriever.py): Guarded optional `store.count()`, `bm25`, and `reranker`; restored exact-symbol pinning (`exact_symbol` first) and balanced round-robin interleaving between `related_class_member` and RRF/semantic candidates; added optional `embedder` injection.
   - [`retrieval/reranker.py`](retrieval/reranker.py): Replaced `.squeeze(-1)` with `.reshape(-1)` for single-item batch safety and added `RERANKER_MODEL` env var support.
3. **Improved Symbol & Traceback Retrieval**:
   - [`retrieval/retriever.py`](retrieval/retriever.py): Added `_known_symbols` caching and `_match_indexed_symbols` so single-word PascalCase symbols (e.g., `Session`, `Request`) match exact metadata without false positives; added `retrieve_by_location(file_hint, line)` to look up the narrowest enclosing AST chunk.
   - [`qa/assistant.py`](qa/assistant.py): Added `_extract_stack_locations` for Python (`File "...", line N`) and Java (`(File.java:N)`) stack frames and merged direct frame hits ahead of hybrid search in `investigate_bug`.
   - [`retrieval/bm25_search.py`](retrieval/bm25_search.py): Indexed `file`, `class_name`, and `name` metadata alongside `code`.
4. **Hardened Storage, Embeddings, LLM Provider & Packaging**:
   - [`embeddings/embedder.py`](embeddings/embedder.py): Added `EMBEDDING_MODEL` env var support via `python-dotenv`.
   - [`vectordb/store.py`](vectordb/store.py): Batched `add_chunks` upserts (`batch_size=500`) to avoid Chroma/SQLite batch-size limits and configured `hnsw:space = cosine`.
   - [`llm/llama_provider.py`](llm/llama_provider.py): Added per-chunk and total context character budgets in `_build_context_prompt`, plus exponential-backoff retries on HTTP `429`/`502`/`503`/`504`.
   - [`pyproject.toml`](pyproject.toml): Configured `testpaths = ["tests"]` and `norecursedirs` so bare `pytest` does not recurse into `data/`.
   - [`requirements.txt`](requirements.txt): Added missing direct dependencies (`transformers`, `numpy`, `tqdm`).
   - [`tests/test_improvements.py`](tests/test_improvements.py): Added 7 unit tests covering batched upserts, BM25 metadata matching, context budgeting, traceback file extraction, PascalCase symbol matching, and stack-frame location lookup.

---

## 3. Architecture Evaluation (Strengths vs. Remaining Gaps)

### Strengths
- **No silent token truncation**: `TransformerSentenceEncoder` in [`embeddings/embedder.py`](embeddings/embedder.py) splits long code chunks into overlapping 256-token windows and merges them with coverage-weighted mean pooling.
- **Portable deterministic chunk IDs**: `create_chunk_id` in [`chunking/ast_chunker.py`](chunking/ast_chunker.py) hashes repository-relative POSIX paths and symbol metadata so IDs stay consistent across machines.
- **Resilient Java boundary detection**: `_mask_text_blocks_for_javalang` and `_find_declaration_end_line` in [`parsing/java_parser.py`](parsing/java_parser.py) handle Java text blocks, comments, strings, and abstract methods accurately.
- **Partial indexing tolerance**: `chunk_repository` in [`chunking/ast_chunker.py`](chunking/ast_chunker.py) skips unparseable files and emits a structured summary instead of aborting the whole repository.

### Remaining Gaps
1. **Default English-prose models**: Default `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` are trained on English web text, not code (now overridable via `EMBEDDING_MODEL` and `RERANKER_MODEL` in `.env`).
2. **Class/method duplication**: Both `PythonASTParser` and `parse_java_file` emit the entire class body as a `class` chunk **and** every method inside it as separate `method` chunks, doubling storage and diluting class embeddings.
3. **Single-repo destructive indexing**: `index_repository` in [`main.py`](main.py) resets the single `code_chunks` collection on every run (`reset=True`), and `clone_repository` in [`ingestion/github.py`](ingestion/github.py) skips existing folders without pulling updates.
4. **Two separate QA pipelines**: [`qa/assistant.py`](qa/assistant.py) + [`llm/llama_provider.py`](llm/llama_provider.py) power the CLI, while [`qa/qa_engine.py`](qa/qa_engine.py) implements a separate local Gemma 4 flow with deterministic citation verification (`_check_source_location`, `build_verified_sources`) not yet shared with `LlamaProvider`.

---

## 4. Next Suggestions for Improvement

### Priority 1 — Parsing & Chunking (Completed on `ast` + `javalang`)
1. **Replaced Full-Class Duplication with Class Skeletons** *(Done)*:
   - [`parsing/python_parser.py`](parsing/python_parser.py): `PythonASTParser._build_class_skeleton` emits class decorators, header, docstring, class attributes, and method signatures without duplicating method bodies.
   - [`parsing/java_parser.py`](parsing/java_parser.py): `_build_type_skeleton` emits type annotations/Javadoc, header, fields, and constructor/method signatures without duplicating method bodies.
2. **Captured Decorators, Annotations, Javadocs & Module-Level Code** *(Done)*:
   - [`parsing/python_parser.py`](parsing/python_parser.py): `_decorator_start_line` includes `@decorator` lines in `start_line`..`end_line`; `parse_python_file` emits a `module` chunk for top-level imports, constants, and statements.
   - [`parsing/java_parser.py`](parsing/java_parser.py): `_expand_start_line` includes contiguous `@Annotations` and `/** ... */` Javadoc comments.
3. **Config & Documentation Chunking** *(Done; Tree-sitter optional)*:
   - [`chunking/ast_chunker.py`](chunking/ast_chunker.py) and [`ingestion/github.py`](ingestion/github.py) now index `.md`, `.toml`, `.yaml`, `.yml`, `.properties`, and `.xml` files into line-bounded `doc` and `config` chunks (skipping files >200 KB).
   - *Note*: `tree-sitter` is not installed in `.venv`; migrating from `ast`/`javalang` to `tree-sitter` remains an optional future upgrade if modern Java 17/21 syntax (`record`, `sealed`) or JS/TS support is needed.

### Priority 2 — Multi-Repo Support, QA Unification & UX *(Completed)*
4. **Supported Multiple Indexed Repositories** *(Done)*:
   - [`ingestion/github.py`](ingestion/github.py): Added `collection_name_for_repo(owner, repo)` and `refresh=True` (`git pull --ff-only`) support in `clone_repository`.
   - [`vectordb/store.py`](vectordb/store.py): Added `ChromaStore.list_collections` to enumerate indexed repositories.
   - [`main.py`](main.py): `index_repository` uses per-repo collections and supports `keep_embedder=True` so interactive sessions reuse the already-loaded `CodeEmbedder`.
5. **Unified LLM Interface, Citation Verification, History & Streaming** *(Done)*:
   - [`llm/llama_provider.py`](llm/llama_provider.py): Added `LLMProvider` `Protocol`, multi-turn `history` support in `generate_answer` / `_execute_chat`, and `stream_answer`.
   - [`qa/assistant.py`](qa/assistant.py): Added `verify_citations` (validating cited file/line spans against `retrieved_chunks`) and sliding-window `history` with `clear_history()`.
6. **Added CLI Subcommands & Built the Streamlit UI** *(Done)*:
   - [`main.py`](main.py): Added `argparse` subcommands (`index`, `ask`, `debug`, `repos`) while preserving interactive mode when invoked with no arguments.
   - [`app.py`](app.py): Added a Streamlit web UI (`streamlit run app.py`) with collection switching, GitHub repo indexing, multi-turn Q&A chat, traceback debugging, and citation/evidence inspection.

### Priority 3 — Automated Evaluation *(Completed)*
7. **Created Golden Retrieval & QA Benchmark** *(Done)*:
   - [`eval/golden_dataset.json`](eval/golden_dataset.json): 24 labeled Q&A and bug-tracing cases (12 for `psf/requests`, 12 for `spring-petclinic`).
   - [`eval/benchmark.py`](eval/benchmark.py): Computes **Recall@K**, **MRR**, **Exact Symbol Hit Rate**, and **Citation Validity** with both retrieval-only and `--with-llm` QA modes (`python -m eval.benchmark --repo requests --collection code_chunks`).
   - [`tests/test_eval_benchmark.py`](tests/test_eval_benchmark.py): Unit tests validating dataset coverage, metric calculations, and end-to-end evaluation runners.

### Interactive LLM Setup, Hardware Detection & Bug Fixes *(Completed)*
8. **Cloud & Local LLM Setup Wizard** *(Done)*:
   - Added [`llm/llm_provider.py`](llm/llm_provider.py), [`llm/cloud_provider.py`](llm/cloud_provider.py), [`llm/hardware_detector.py`](llm/hardware_detector.py), [`llm/model_recommender.py`](llm/model_recommender.py), [`llm/model_downloader.py`](llm/model_downloader.py), [`llm/local_provider.py`](llm/local_provider.py), [`llm/config_manager.py`](llm/config_manager.py), and [`llm/llm_manager.py`](llm/llm_manager.py).
   - Integrated into [`main.py`](main.py) (`setup` subcommand + Settings menu) and [`app.py`](app.py).
   - Verified via [`tests/test_llm_setup_upgrade.py`](tests/test_llm_setup_upgrade.py).
9. **Codebase Bug Fixes** *(Done)*:
   - [`main.py`](main.py): Added `load_dotenv()` at startup so `.env` `CHROMA_PATH` and `COLLECTION_NAME` overrides are honored.
   - [`llm/config_manager.py`](llm/config_manager.py): Prevented `keyring:` credential refs from silently falling back to stale `LLAMA_API_KEY` env vars when keyring lookup returns empty.
   - [`llm/local_provider.py`](llm/local_provider.py): Set `pad_token_id = eos_token_id` when unset on causal LM tokenizers to prevent generation failures.
   - [`parsing/python_parser.py`](parsing/python_parser.py): Fixed one-liner method skeletons (`def foo(self): return x`) so method bodies are not leaked into `class` chunks.
   - [`parsing/java_parser.py`](parsing/java_parser.py): Updated `_expand_start_line` to include multi-line `@Annotation(...)` blocks above declarations.
   - Verified via [`tests/test_bug_fixes.py`](tests/test_bug_fixes.py).

