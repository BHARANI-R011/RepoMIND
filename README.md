# RepoMIND — Repository Intelligence & Bug-Tracing Assistant

RepoMIND is a local-first RAG assistant for **Python**, **Java**, and **TypeScript/JavaScript** codebases. It indexes GitHub repositories into ChromaDB using AST/structural chunking, retrieves evidence via hybrid semantic + BM25 + RRF + exact symbol + cross-encoder reranking, and answers questions or auto-detects/diagnoses bugs using either **Cloud LLMs** or **Local LLMs**.

> 📖 For full step-by-step instructions, see [docs/USAGE_GUIDE.md](docs/USAGE_GUIDE.md).

---

## Features

- **First-Launch LLM Setup Wizard**:
  - **Option 1 — Cloud LLM**: Connect to Groq, Fireworks AI, OpenRouter, Together AI, OpenAI, or any OpenAI-compatible endpoint with masked API key input, live connection validation, and secure credential storage (OS keyring when available, or gitignored `.env`).
  - **Option 2 — Local LLM**: Automatically detects OS, CPU, RAM, disk space, NVIDIA CUDA (verified with actual tensor compute), and `bitsandbytes` availability; recommends up to 3 compatible models (*Best Performance*, *Balanced*, *Lightweight*) with approximate RAM/VRAM estimates; downloads into `models/` with disk checks and integrity verification; and verifies model loading and sample generation before saving.
- **Easy Mode Switching**: Switch between Cloud and Local modes at any time from interactive mode (`Settings`) or via `python main.py setup`.
- **Incremental Indexing & Refresh**: Stores each repository in its own Chroma collection (`<owner>__<repo>`) with content-hash incremental sync (`--full-reindex` to rebuild) and `--refresh` (`git pull --ff-only`).
- **Auto Bug & Error Detector & Code Explorer**: Built-in static scanner (`qa/auto_detector.py`), automated project test/typecheck runner, interactive symbol browser, and 1-click AI diagnosis in the Streamlit UI.
- **Hybrid Retrieval & Stack-Frame Localization**: Combines dense sliding-window embeddings, BM25 over code + metadata, RRF fusion, exact symbol lookup, cross-encoder reranking, and direct `(file, line)` stack-frame matching.
- **CLI & Streamlit Web UI**: Use interactive mode, `argparse` subcommands (`index`, `ask`, `debug`, `repos`, `setup`), or `streamlit run app.py`.

---

## Quick Start

### 1. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Interactive Mode (First Launch Wizard)
```powershell
.\.venv\Scripts\python.exe main.py
```
On first launch, RepoMIND will ask whether you want to use:
- `[1] Cloud LLM — Use an API key`
- `[2] Local LLM — Download and run a model on your computer`

Your non-secret settings are saved in `.repomind/config.json` (gitignored), and downloaded local models are stored in `models/` (gitignored).

### 3. CLI Subcommands
```powershell
# Reconfigure or switch between Cloud and Local LLM
.\.venv\Scripts\python.exe main.py setup

# Clone and index a GitHub repository
.\.venv\Scripts\python.exe main.py index https://github.com/psf/requests --refresh

# List indexed collections
.\.venv\Scripts\python.exe main.py repos

# Ask a question
.\.venv\Scripts\python.exe main.py ask "How does Session mount adapters?" --collection psf__requests

# Diagnose a traceback
.\.venv\Scripts\python.exe main.py debug --traceback "File \"src/requests/sessions.py\", line 740, in send" --collection psf__requests
```

### 4. Streamlit Web UI
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### 5. Running Tests & Evaluation Benchmark
```powershell
# Run all unit tests
.\.venv\Scripts\python.exe -m pytest -v

# Run retrieval benchmark against an indexed collection
.\.venv\Scripts\python.exe -m eval.benchmark --repo requests --collection code_chunks
```

