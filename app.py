"""Interactive, user-friendly Streamlit Web UI for RepoMIND."""

from __future__ import annotations

import json
import time
import streamlit as st

from embeddings.embedder import CodeEmbedder
from ingestion.github import clone_repository, collection_name_for_repo
from llm.cloud_provider import CLOUD_PROVIDERS, validate_cloud_credentials
from llm.config_manager import LLMConfig
from llm.hardware_detector import detect_hardware
from llm.llm_manager import LLMManager
from llm.model_downloader import download_model, model_dir_for, verify_local_model
from llm.model_recommender import recommend_models
from main import CHROMA_PATH, DATA_DIR, index_repository, validate_github_url
from qa.assistant import CodeRAGAssistant
from qa.auto_detector import (
    DetectedIssue,
    resolve_repo_path_for_collection,
    run_project_checks,
    scan_repository,
)
from vectordb.store import ChromaStore


st.set_page_config(
    page_title="RepoMIND — Repository Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.2rem; }
    .repomind-badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .badge-error { background: #fee2e2; color: #991b1b; }
    .badge-warning { background: #fef3c7; color: #92400e; }
    .badge-info { background: #e0f2fe; color: #075985; }
    .badge-ok { background: #dcfce7; color: #166534; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading RepoMIND embedding model...")
def get_embedder() -> CodeEmbedder:
    return CodeEmbedder()


@st.cache_data(show_spinner=False)
def get_hardware_recommendations():
    profile = detect_hardware()
    recs = recommend_models(profile)
    return profile, recs


@st.cache_resource(show_spinner="Loading RepoMIND retrieval & LLM engine...")
def get_assistant(collection_name: str, provider_key: str) -> CodeRAGAssistant:
    _, provider = LLMManager().ensure_configured(interactive=False)
    return CodeRAGAssistant(
        provider=provider,
        chroma_path=CHROMA_PATH,
        collection_name=collection_name,
        embedder=get_embedder(),
    )


@st.cache_data(show_spinner=False)
def load_collection_index(collection_name: str) -> list[dict]:
    """Load chunk metadata and code for interactive Code Explorer."""
    store = ChromaStore(persist_path=CHROMA_PATH, collection_name=collection_name, reset=False)
    rows = store.collection.get(include=["documents", "metadatas"])
    ids = rows.get("ids") or []
    docs = rows.get("documents") or [""] * len(ids)
    metas = rows.get("metadatas") or [{} for _ in ids]
    items = []
    for cid, doc, meta in zip(ids, docs, metas):
        m = meta or {}
        items.append({
            "chunk_id": cid,
            "file": str(m.get("file") or ""),
            "name": str(m.get("name") or ""),
            "class_name": str(m.get("class_name") or ""),
            "type": str(m.get("type") or ""),
            "language": str(m.get("language") or ""),
            "start_line": int(m.get("start_line") or 0),
            "end_line": int(m.get("end_line") or 0),
            "code": doc or "",
        })
    items.sort(key=lambda x: (x["file"], x["start_line"], x["name"]))
    return items


def render_evidence(res: dict) -> None:
    citations = res.get("verified_citations") or []
    if citations:
        verified_count = sum(1 for c in citations if c.get("verified"))
        with st.expander(f"Citation Verification ({verified_count}/{len(citations)} verified)", expanded=False):
            for cit in citations:
                badge = "✅" if cit["verified"] else "⚠️"
                span = f":L{cit['start_line']}" if cit.get("start_line") else ""
                if cit.get("end_line") and cit.get("end_line") != cit.get("start_line"):
                    span += f"-{cit['end_line']}"
                st.markdown(f"- {badge} `{cit['file']}{span}`")

    chunks = res.get("retrieved_chunks") or []
    if chunks:
        with st.expander(f"Retrieved Code Evidence ({len(chunks)} chunks)", expanded=False):
            for idx, chunk in enumerate(chunks, start=1):
                meta = chunk.get("metadata") or {}
                st.markdown(
                    f"**{idx}. `{meta.get('file', '')}`** "
                    f"(Lines {meta.get('start_line', '?')}-{meta.get('end_line', '?')}) "
                    f"— `{meta.get('name', '')}` · *{chunk.get('match_type', 'semantic')}*"
                )
                st.code(chunk.get("code", ""), language=meta.get("language") or None)


def _severity_badge(severity: str) -> str:
    cls = {
        "error": "badge-error",
        "warning": "badge-warning",
        "info": "badge-info",
    }.get(severity, "badge-info")
    return f'<span class="repomind-badge {cls}">{severity.upper()}</span>'


def _export_chat_markdown(messages: list[dict]) -> str:
    lines = ["# RepoMIND Conversation Export\n"]
    for msg in messages:
        role = "User" if msg.get("role") == "user" else "RepoMIND Assistant"
        lines.append(f"## {role}\n\n{msg.get('content', '')}\n")
        if msg.get("meta"):
            lines.append(f"*{msg['meta']}*\n")
    return "\n".join(lines)


# ==============================================================================
# Sidebar: Repository Management & Cloud/Local LLM Switcher
# ==============================================================================
with st.sidebar:
    st.title("🧠 RepoMIND")
    st.caption("Interactive Repository Intelligence & Bug Detector")
    st.divider()

    st.subheader("1. Active Repository")
    collections = ChromaStore.list_collections(CHROMA_PATH)
    selected_collection = st.selectbox(
        "Indexed Collection",
        options=collections if collections else ["(none indexed yet)"],
        label_visibility="collapsed",
    )

    with st.expander("➕ Index a GitHub Repository", expanded=not bool(collections)):
        repo_url = st.text_input("GitHub Repository URL", placeholder="https://github.com/owner/repo")
        refresh_repo = st.checkbox("Pull latest changes if already cloned", value=False)
        full_reindex = st.checkbox("Full re-index (ignore incremental cache)", value=False)
        if st.button("Index Repository", use_container_width=True, type="primary"):
            try:
                owner, repo_name = validate_github_url(repo_url)
                col_name = collection_name_for_repo(owner, repo_name)
                with st.spinner(f"Cloning & indexing {owner}/{repo_name}..."):
                    repo_path = clone_repository(
                        repo_url,
                        output_dir=str(DATA_DIR / "repositories" / owner),
                        refresh=refresh_repo,
                    )
                    count, _ = index_repository(
                        repo_path,
                        collection_name=col_name,
                        incremental=not full_reindex,
                    )
                get_assistant.clear()
                load_collection_index.clear()
                st.success(f"Indexed {count} chunks into `{col_name}`.")
                st.rerun()
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")

    st.divider()
    st.subheader("2. LLM Mode (Cloud / Local)")
    manager = LLMManager()
    saved_cfg = manager.config_manager.load()
    default_mode_idx = 1 if (saved_cfg and saved_cfg.provider_type == "local") else 0
    selected_mode = st.radio(
        "Inference Mode",
        options=["☁️ Cloud API Key", "💻 Local LLM"],
        index=default_mode_idx,
        horizontal=True,
        label_visibility="collapsed",
    )

    llm_mode_label = "Not configured"
    llm_model_label = "N/A"
    if saved_cfg:
        ok_cfg, cfg_msg = manager.validate_saved_config(saved_cfg)
        llm_mode_label = saved_cfg.provider_type.upper()
        llm_model_label = saved_cfg.cloud_model if saved_cfg.provider_type == "cloud" else saved_cfg.local_model_name
        st.caption(f"**Active:** {llm_mode_label} (`{llm_model_label}`)")
        if not ok_cfg:
            st.warning(cfg_msg)

    if selected_mode == "☁️ Cloud API Key":
        with st.expander("Configure Cloud API Key", expanded=not bool(saved_cfg and saved_cfg.provider_type == "cloud")):
            provider_ids = list(CLOUD_PROVIDERS.keys())
            default_prov = saved_cfg.cloud_provider if (saved_cfg and saved_cfg.cloud_provider in CLOUD_PROVIDERS) else "groq"
            prov_id = st.selectbox(
                "Cloud Provider",
                options=provider_ids,
                index=provider_ids.index(default_prov),
                format_func=lambda pid: CLOUD_PROVIDERS[pid].name,
            )
            spec = CLOUD_PROVIDERS[prov_id]
            base_url_val = (
                saved_cfg.cloud_base_url
                if (saved_cfg and saved_cfg.cloud_provider == prov_id and prov_id == "custom")
                else spec.base_url
            )
            if prov_id == "custom":
                base_url_val = st.text_input("OpenAI-Compatible Base URL", value=base_url_val)

            default_model = (
                saved_cfg.cloud_model
                if (saved_cfg and saved_cfg.cloud_provider == prov_id and saved_cfg.cloud_model)
                else spec.default_model
            )
            model_val = st.text_input("Model Name", value=default_model)
            existing_key = manager.config_manager.resolve_api_key(saved_cfg)
            api_key_input = st.text_input(
                "API Key",
                type="password",
                placeholder="Saved key detected (enter new key to replace)" if existing_key else "Paste API key here",
            )
            if st.button("Save & Switch to Cloud LLM", use_container_width=True, type="primary"):
                key_to_use = api_key_input.strip() or existing_key
                if not key_to_use:
                    st.error("Please enter an API key.")
                else:
                    with st.spinner("Validating API key..."):
                        ok, msg = validate_cloud_credentials(
                            base_url=base_url_val.strip(),
                            api_key=key_to_use,
                            model=model_val.strip(),
                        )
                    if not ok:
                        st.error(msg)
                    else:
                        cred_ref = manager.config_manager.store_api_key(prov_id, key_to_use)
                        new_cfg = LLMConfig(
                            provider_type="cloud",
                            cloud_provider=prov_id,
                            cloud_base_url=base_url_val.strip(),
                            cloud_model=model_val.strip(),
                            credential_ref=cred_ref,
                        )
                        manager.config_manager.save(new_cfg)
                        get_assistant.clear()
                        st.success(f"Switched to Cloud LLM ({prov_id}: {model_val.strip()}).")
                        st.rerun()
    else:
        with st.expander("Configure Local LLM", expanded=not bool(saved_cfg and saved_cfg.provider_type == "local")):
            hw_profile, hw_recs = get_hardware_recommendations()
            hw_label = (
                f"{hw_profile.gpu_model} ({hw_profile.gpu_vram_gb:.1f} GB VRAM)"
                if hw_profile.gpu_model
                else f"CPU ({hw_profile.available_ram_gb:.1f} GB RAM free)"
            )
            st.caption(f"Hardware: {hw_label}")

            rec_names = [r.model_name for r in hw_recs]
            model_choices = [*rec_names, "Custom Hugging Face Model ID"]
            default_local = (
                saved_cfg.local_model_name
                if (saved_cfg and saved_cfg.local_model_name in rec_names)
                else (rec_names[0] if rec_names else model_choices[-1])
            )
            chosen_option = st.selectbox(
                "Local Model",
                options=model_choices,
                index=model_choices.index(default_local) if default_local in model_choices else 0,
            )
            if chosen_option == "Custom Hugging Face Model ID":
                local_model_id = st.text_input(
                    "Hugging Face Model ID",
                    value=(saved_cfg.local_model_name if saved_cfg else "Qwen/Qwen2.5-Coder-1.5B-Instruct"),
                )
                est_size = 2.0
                ctx_len = 4096
            else:
                rec_obj = next(r for r in hw_recs if r.model_name == chosen_option)
                local_model_id = rec_obj.model_name
                est_size = rec_obj.download_size_gb
                ctx_len = rec_obj.context_length
                st.caption(f"{rec_obj.tier_label} · {rec_obj.parameter_count} · {rec_obj.quantization} (~{rec_obj.estimated_vram_gb:.1f} GB VRAM)")

            device_pref = st.selectbox("Device", options=["auto", "cuda", "cpu"], index=0)
            quant_choice = st.selectbox(
                "Quantization",
                options=["4-bit NF4 (bitsandbytes)", "FP16/FP32"],
                index=0 if (hw_profile.recommended_device == "cuda" and hw_profile.bitsandbytes_available) else 1,
            )

            if st.button("Download / Switch to Local LLM", use_container_width=True, type="primary"):
                clean_model = local_model_id.strip()
                if not clean_model:
                    st.error("Model ID cannot be empty.")
                else:
                    target_dir = model_dir_for(clean_model)
                    is_ready, _ = verify_local_model(target_dir)
                    ok = True
                    msg = ""
                    resolved_path = target_dir
                    if not is_ready:
                        with st.spinner(f"Downloading '{clean_model}' (~{est_size:.1f} GB)..."):
                            ok, msg, resolved_path = download_model(clean_model, estimated_size_gb=est_size)
                    if not ok or resolved_path is None:
                        st.error(msg or "Failed to prepare local model.")
                    else:
                        new_cfg = LLMConfig(
                            provider_type="local",
                            local_model_name=clean_model,
                            local_model_path=str(resolved_path),
                            inference_backend="transformers+bitsandbytes" if "4-bit" in quant_choice else "transformers",
                            context_length=ctx_len,
                            device_preference=device_pref,
                            quantization=quant_choice,
                        )
                        manager.config_manager.save(new_cfg)
                        get_assistant.clear()
                        st.success(f"Switched to Local LLM ({clean_model}).")
                        st.rerun()

    top_k = st.slider("Evidence Chunks (Top-K)", min_value=2, max_value=12, value=5)
    provider_cache_key = (
        f"{saved_cfg.provider_type}:{saved_cfg.cloud_model}:{saved_cfg.local_model_name}:{saved_cfg.device_preference}:{saved_cfg.quantization}"
        if saved_cfg
        else "env_default"
    )

    c_btn1, c_btn2 = st.columns(2)
    if c_btn1.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state["messages"] = []
        if collections:
            try:
                get_assistant(selected_collection, provider_cache_key).clear_history()
            except Exception:
                pass
        st.rerun()

    if st.session_state.get("messages"):
        c_btn2.download_button(
            "⬇️ Export MD",
            data=_export_chat_markdown(st.session_state["messages"]),
            file_name=f"{selected_collection}_chat.md",
            mime="text/markdown",
            use_container_width=True,
        )


# ==============================================================================
# Main Content Area
# ==============================================================================
if not collections:
    st.title("Welcome to RepoMIND")
    st.info("Index any public GitHub repository from the sidebar to start asking questions, browsing symbols, or auto-detecting bugs.")
    st.stop()

try:
    assistant = get_assistant(selected_collection, provider_cache_key)
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

local_repo_path = resolve_repo_path_for_collection(selected_collection, DATA_DIR)
chunk_count = assistant.retriever.store.count() if hasattr(assistant.retriever, "store") else 0

# Top Status Metrics Bar
m1, m2, m3, m4 = st.columns(4)
m1.metric("Active Collection", selected_collection)
m2.metric("Indexed Chunks", f"{chunk_count:,}")
m3.metric("LLM Engine", llm_model_label)
m4.metric("Local Checkout", "Available" if local_repo_path else "Index Only")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

tab_qa, tab_auto, tab_explorer, tab_manual = st.tabs([
    "💬 Ask Repository",
    "🔍 Auto Bug & Error Detector",
    "📂 Code Explorer",
    "🐛 Manual Traceback Debugger",
])


# ------------------------------------------------------------------------------
# Tab 1: Ask Repository (with Live Streaming + Follow-Up Chips)
# ------------------------------------------------------------------------------
with tab_qa:
    if not st.session_state["messages"]:
        st.caption("Try asking about architecture, entry points, API routes, or specific classes/functions.")
        ex_cols = st.columns(3)
        examples = [
            "What is the overall architecture and main entry point?",
            "How are errors and exceptions handled in this codebase?",
            "List the core classes or API endpoints and their responsibilities.",
        ]
        for idx, example in enumerate(examples):
            if ex_cols[idx].button(example, use_container_width=True):
                st.session_state["pending_prompt"] = example
                st.rerun()

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])
            if msg.get("result"):
                render_evidence(msg["result"])

    # Quick follow-up chips after an assistant response
    if st.session_state["messages"] and st.session_state["messages"][-1]["role"] == "assistant":
        f_cols = st.columns(3)
        followups = [
            ("💡 Show usage examples", "Show concrete usage examples from the retrieved files."),
            ("⚠️ Edge cases & risks", "What edge cases or failure modes exist in this implementation?"),
            ("🧪 Suggest unit tests", "Suggest targeted unit tests to verify this behavior."),
        ]
        for idx, (label, prompt_text) in enumerate(followups):
            if f_cols[idx].button(label, key=f"followup_{len(st.session_state['messages'])}_{idx}", use_container_width=True):
                st.session_state["pending_prompt"] = prompt_text
                st.rerun()

    user_prompt = st.chat_input("Ask a question about the repository...")
    if not user_prompt and st.session_state.get("pending_prompt"):
        user_prompt = st.session_state.pop("pending_prompt")

    if user_prompt:
        st.session_state["messages"].append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            can_stream = callable(getattr(assistant.provider, "stream_answer", None))
            streamed_ok = False
            res: dict = {}

            if can_stream:
                try:
                    t0 = time.perf_counter()
                    with st.spinner("Retrieving relevant code evidence..."):
                        retrieved = assistant.retriever.retrieve(user_prompt, n_results=top_k)
                    history_arg = list(assistant.history) if assistant.history else None
                    answer_text = st.write_stream(
                        assistant.provider.stream_answer(
                            question=user_prompt,
                            retrieved_chunks=retrieved,
                            history=history_arg,
                        )
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000
                    if answer_text:
                        assistant._record_turn(user_prompt, str(answer_text))
                    citations = assistant.verify_citations(str(answer_text), retrieved)
                    res = {
                        "success": True,
                        "answer": str(answer_text),
                        "model": getattr(assistant.provider, "model", llm_model_label),
                        "latency_ms": elapsed_ms,
                        "retrieved_chunks": retrieved,
                        "verified_citations": citations,
                    }
                    streamed_ok = True
                except Exception:
                    streamed_ok = False

            if not streamed_ok:
                with st.spinner("Searching codebase & synthesizing grounded answer..."):
                    res = assistant.ask(user_prompt, n_results=top_k)
                if res.get("success"):
                    st.markdown(res["answer"])

            if res.get("success"):
                meta_line = f"Model: `{res.get('model', '')}` · Latency: {res.get('latency_ms', 0):.0f} ms"
                st.caption(meta_line)
                render_evidence(res)
                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": res["answer"],
                    "meta": meta_line,
                    "result": res,
                })
                st.rerun()
            else:
                st.error(res.get("error") or "Unknown error")


# ------------------------------------------------------------------------------
# Tab 2: Auto Bug & Error Detector
# ------------------------------------------------------------------------------
with tab_auto:
    st.subheader("Automated Codebase Bug & Error Scanner")
    if not local_repo_path:
        st.warning(
            "Local repository folder was not found under `data/`. "
            "Re-index the GitHub URL from the sidebar to enable automated file scanning and test checks."
        )
    else:
        st.caption(f"Scanning local repository: `{local_repo_path}`")
        act1, act2 = st.columns(2)
        if act1.button("🔍 Scan Codebase for Bugs & Errors", use_container_width=True, type="primary"):
            with st.spinner("Running AST syntax, bug-pattern, and security scan..."):
                st.session_state[f"scan_{selected_collection}"] = scan_repository(local_repo_path)

        if act2.button("🧪 Run Project Checks / Tests", use_container_width=True):
            with st.spinner("Running detected project checks (pytest / typecheck / build)..."):
                st.session_state[f"checks_{selected_collection}"] = run_project_checks(local_repo_path)

        check_res = st.session_state.get(f"checks_{selected_collection}")
        if check_res:
            st.divider()
            if not check_res.get("ran"):
                st.info(check_res.get("output", ""))
            elif check_res.get("passed"):
                st.success(f"Project check passed (`{check_res.get('command')}`)")
                with st.expander("Check Output", expanded=False):
                    st.code(check_res.get("output", ""), language="text")
            else:
                st.error(f"Project check failed (`{check_res.get('command')}`)")
                st.code(check_res.get("output", "")[:4000], language="text")
                if st.button("🤖 Diagnose Check Failure with AI", key="diag_check_btn"):
                    with st.spinner("Analyzing failure against indexed codebase..."):
                        diag = assistant.investigate_bug(check_res.get("output", "")[:4000], n_results=max(top_k, 6))
                    st.session_state[f"auto_diag_{selected_collection}"] = diag

        scan_res = st.session_state.get(f"scan_{selected_collection}")
        if scan_res:
            st.divider()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Files Scanned", scan_res["files_scanned"])
            c2.metric("Errors", scan_res["errors"])
            c3.metric("Warnings", scan_res["warnings"])
            c4.metric("Info", scan_res["info"])

            issues = scan_res.get("issues") or []
            if not issues:
                st.success("No syntax errors, common bug patterns, or hardcoded secret issues detected!")
            else:
                f_col1, f_col2, f_col3 = st.columns([2, 2, 1])
                sev_filter = f_col1.multiselect(
                    "Filter by Severity",
                    options=["error", "warning", "info"],
                    default=["error", "warning"],
                )
                file_filter = f_col2.text_input("Filter by File Path", placeholder="e.g. src/ or .py")
                f_col3.write("")
                f_col3.download_button(
                    "⬇️ JSON Report",
                    data=json.dumps(scan_res, indent=2),
                    file_name=f"{selected_collection}_scan.json",
                    mime="application/json",
                    use_container_width=True,
                )

                filtered = [
                    i for i in issues
                    if i["severity"] in sev_filter
                    and (not file_filter.strip() or file_filter.strip().lower() in i["file"].lower())
                ]
                st.caption(f"Showing {len(filtered)} of {len(issues)} detected findings (max 50 displayed).")

                for idx, raw_issue in enumerate(filtered[:50]):
                    issue = DetectedIssue(**raw_issue)
                    with st.container(border=True):
                        head_col, btn_col = st.columns([4, 1])
                        with head_col:
                            st.markdown(
                                f"{_severity_badge(issue.severity)} **{issue.title}** — "
                                f"`{issue.file}:{issue.line}`",
                                unsafe_allow_html=True,
                            )
                            st.caption(issue.description)
                            if issue.snippet:
                                st.code(issue.snippet)
                        with btn_col:
                            if st.button("🤖 Diagnose & Fix", key=f"diag_{selected_collection}_{idx}", use_container_width=True):
                                with st.spinner("Diagnosing issue with RepoMIND AI..."):
                                    diag = assistant.investigate_bug(issue.to_error_report(), n_results=max(top_k, 6))
                                st.session_state[f"auto_diag_{selected_collection}"] = diag

        auto_diag = st.session_state.get(f"auto_diag_{selected_collection}")
        if auto_diag:
            st.divider()
            st.subheader("🤖 AI Root-Cause Diagnosis & Proposed Fix")
            if auto_diag.get("success"):
                st.markdown(auto_diag["diagnosis"])
                render_evidence(auto_diag)
            else:
                st.error(auto_diag.get("error") or "Diagnosis failed.")


# ------------------------------------------------------------------------------
# Tab 3: Interactive Code Explorer
# ------------------------------------------------------------------------------
with tab_explorer:
    st.subheader("Interactive Code & Symbol Explorer")
    all_items = load_collection_index(selected_collection)
    if not all_items:
        st.info("No chunks indexed in this collection.")
    else:
        ef1, ef2, ef3 = st.columns([2, 1, 1])
        search_txt = ef1.text_input("Search symbol or file path", placeholder="e.g. HTTPAdapter, routes/gemini.ts")
        langs = sorted({i["language"] for i in all_items if i["language"]})
        types = sorted({i["type"] for i in all_items if i["type"]})
        sel_langs = ef2.multiselect("Language", options=langs, default=langs)
        sel_types = ef3.multiselect("Chunk Type", options=types, default=types)

        q = search_txt.strip().lower()
        filtered_items = [
            i for i in all_items
            if i["language"] in sel_langs
            and i["type"] in sel_types
            and (not q or q in i["file"].lower() or q in i["name"].lower() or q in i["class_name"].lower())
        ]
        st.caption(f"Matched {len(filtered_items)} of {len(all_items)} indexed symbols/chunks.")

        if filtered_items:
            display_items = filtered_items[:200]
            labels = [
                f"{item['file']}:{item['start_line']}-{item['end_line']} · {item['type']} {item['name']}"
                for item in display_items
            ]
            chosen_idx = st.selectbox("Select Symbol / Chunk", options=range(len(display_items)), format_func=lambda idx: labels[idx])
            chosen_item = display_items[chosen_idx]

            info_col, action_col = st.columns([4, 1])
            with info_col:
                st.markdown(
                    f"**File:** `{chosen_item['file']}` (Lines `{chosen_item['start_line']}–{chosen_item['end_line']}`) · "
                    f"**Language:** `{chosen_item['language']}` · **Type:** `{chosen_item['type']}`"
                )
            with action_col:
                if st.button("💬 Explain with AI", use_container_width=True, type="primary"):
                    st.session_state["pending_prompt"] = (
                        f"Explain `{chosen_item['name']}` in `{chosen_item['file']}` "
                        f"(lines {chosen_item['start_line']}-{chosen_item['end_line']}) and how it interacts with the rest of the codebase."
                    )
                    st.info("Question queued in the **💬 Ask Repository** tab — switch to that tab to view the answer!")

            st.code(chosen_item["code"], language=chosen_item["language"] or None)


# ------------------------------------------------------------------------------
# Tab 4: Manual Traceback Debugger
# ------------------------------------------------------------------------------
with tab_manual:
    st.subheader("Manual Traceback & Error Log Debugger")
    st.caption("Paste any Python, Java, TypeScript, or Node.js stack trace or error log.")
    traceback_input = st.text_area(
        "Error / Stack Trace",
        height=200,
        placeholder='File "src/requests/sessions.py", line 740, in send...',
        label_visibility="collapsed",
    )
    if st.button("Diagnose Traceback", type="primary"):
        if not traceback_input.strip():
            st.warning("Please paste a traceback or error message.")
        else:
            with st.spinner("Localizing stack frames and diagnosing..."):
                res = assistant.investigate_bug(traceback_input, n_results=max(top_k, 6))
            if res["success"]:
                st.markdown(res["diagnosis"])
                render_evidence(res)
            else:
                st.error(res.get("error") or "Unknown error")
