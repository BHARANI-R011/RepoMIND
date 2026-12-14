"""Backward-compatible wrapper delegating to CodeRAGAssistant and LLMManager."""

from __future__ import annotations

from llm.llm_manager import LLMManager
from qa.assistant import CodeRAGAssistant


class CodeRAG:
    """Legacy entry point kept for compatibility; delegates to RepoMINDAssistant."""

    def __init__(
        self,
        chroma_path: str = "data/chroma_db",
        collection_name: str = "code_chunks",
    ):
        _, provider = LLMManager().ensure_configured(interactive=False)
        self.assistant = CodeRAGAssistant(
            provider=provider,
            chroma_path=chroma_path,
            collection_name=collection_name,
        )

    def answer_question(self, question: str, n_results: int = 5) -> str:
        res = self.assistant.ask(question, n_results=n_results)
        if res.get("success"):
            return str(res.get("answer") or "")
        raise RuntimeError(res.get("error") or "QA failed.")


if __name__ == "__main__":
    from main import start_interactive_session

    start_interactive_session()
