# RepoMIND — Complete Setup & Usage Guide

RepoMIND is a local-first Repository Intelligence & Bug-Tracing Assistant supporting **Python**, **Java**, **TypeScript/JavaScript** (`.ts`, `.tsx`, `.js`, `.jsx`, `.mjs`, `.cjs`), and configuration/documentation files (`.md`, `.toml`, `.yaml`, `.yml`, `.properties`, `.xml`).

---

## 1. Environment Setup

Always run RepoMIND using the project virtual environment (`.venv`) so all dependencies (`chromadb`, `torch`, `transformers`, `javalang`, `streamlit`, `pytest`) match tested versions.

```powershell
# Activate the virtual environment (Windows PowerShell)
cd c:\CodeRAG
.\.venv\Scripts\Activate.ps1
```

If setting up from scratch on a new machine:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 2. Configure Your LLM (Cloud API Key or Local Model)

You can configure or switch between **Cloud API Key** and **Local LLM** at any time — either from the **Streamlit Web UI sidebar** or via the **CLI setup wizard**:

```powershell
.\.venv\Scripts\python.exe main.py setup
```

### Option A: Cloud API Key
- Supported providers: **Groq**, **Google Gemini**, **OpenAI**, **OpenRouter**, **Fireworks AI**, **Together AI**, or any **Custom** OpenAI-compatible endpoint.
- API keys are stored securely (OS keyring if available, otherwise gitignored `.env`).
- Non-secret settings are saved in `.repomind/config.json`.

### Option B: Local LLM
- RepoMIND automatically inspects your CPU, RAM, disk space, and NVIDIA GPU/VRAM (`bitsandbytes` 4-bit NF4 support).
- On a 4 GB VRAM GPU (e.g., RTX 3050 Laptop), `Qwen/Qwen2.5-Coder-1.5B-Instruct` (4-bit) is recommended for reliable headroom alongside the embedding and reranker models.
- Models are downloaded into `models/` and verified before saving.

---

## 3. Running the Interactive Web UI (Recommended)

Launch Streamlit from `c:\CodeRAG`:
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### Using the Web UI
1. **Index a GitHub Repository (Sidebar → `➕ Index a GitHub Repository`):**
   - Paste a **public GitHub repository root URL** (e.g., `https://github.com/psf/requests` or `https://github.com/owner/repo`).
   - Do **not** paste a branch, file, or subfolder URL.
   - Re-indexing uses **incremental sync** by default (skipping unchanged chunks and pruning deleted ones). Check **Full re-index** only if you want to rebuild from scratch.
2. **Switch LLM Mode (Sidebar → `2. LLM Mode (Cloud / Local)`):**
   - Toggle between `☁️ Cloud API Key` and `💻 Local LLM` and click **Save & Switch** without restarting the app.
3. **💬 Ask Repository Tab:**
   - Ask questions about architecture, endpoints, or functions (answers stream live for Cloud LLMs).
   - Use the **Follow-Up** chips below answers, inspect **Citation Verification** & **Retrieved Code Evidence**, or click **⬇️ Export MD** in the sidebar to save the chat.
4. **🔍 Auto Bug & Error Detector Tab:**
   - Click **🔍 Scan Codebase for Bugs & Errors** to run static AST syntax, bug-pattern, and secret checks.
   - Click **🧪 Run Project Checks / Tests** to auto-run `pytest`, `pnpm/npm typecheck`, or `mvn test-compile`.
   - Click **🤖 Diagnose & Fix** on any finding or failed check to get an AI root-cause analysis and proposed fix.
5. **📂 Code Explorer Tab:**
   - Search and filter all indexed files/symbols by keyword, language, or chunk type, inspect source code, and click **💬 Explain with AI** to ask about any symbol.
6. **🐛 Manual Traceback Debugger Tab:**
   - Paste any Python, Java, or TypeScript/Node.js stack trace or error log for direct stack-frame localization and diagnosis.

---

## 4. Running via CLI (`main.py`)

### Interactive Mode
```powershell
.\.venv\Scripts\python.exe main.py
```

### Direct Subcommands
```powershell
# 1. Clone and index a GitHub repository (incremental sync by default)
.\.venv\Scripts\python.exe main.py index https://github.com/owner/repo

# Pull latest git changes and update index incrementally
.\.venv\Scripts\python.exe main.py index https://github.com/owner/repo --refresh

# Force a full rebuild from scratch
.\.venv\Scripts\python.exe main.py index https://github.com/owner/repo --full-reindex

# 2. List all indexed ChromaDB collections
.\.venv\Scripts\python.exe main.py repos

# 3. Ask a question against a specific collection
.\.venv\Scripts\python.exe main.py ask "How does authentication work?" --collection owner__repo

# 4. Diagnose a traceback string or log file
.\.venv\Scripts\python.exe main.py debug --traceback path\to\error.log --collection owner__repo
```

---

## 5. Important Notes & Troubleshooting

- **Embedding Model Consistency:** Keep the same `EMBEDDING_MODEL` in `.env` between indexing and querying. If you change `EMBEDDING_MODEL` (e.g., between `all-MiniLM-L6-v2` 384-dim and `jinaai/jina-embeddings-v2-base-code` 768-dim), re-index with `--full-reindex` (or check **Full re-index** in the UI).
- **GitHub Clone SSL Errors on Corporate/Proxy Networks:** If `git clone` fails with `SEC_E_UNTRUSTED_ROOT`, clone the repository manually from a terminal where your proxy root certificate is trusted into `data\repositories\<owner>\<repo>`, then run `index_repository` or re-index via the UI.
- **Running Tests & Benchmarks:**
  ```powershell
  # Run full unit & integration test suite
  .\.venv\Scripts\pytest.exe -q

  # Run retrieval benchmark
  .\.venv\Scripts\python.exe -m eval.benchmark --repo requests --collection psf__requests
  ```
