"""Unit tests for CodeRAGAssistant orchestration."""

from qa.assistant import CodeRAGAssistant


class FakeRetriever:
    def retrieve(self, query: str, n_results: int = 5):
        return [
            {
                "chunk_id": "chunk_1",
                "code": "def mount(prefix, adapter): pass",
                "metadata": {
                    "file": "src/requests/sessions.py",
                    "start_line": 700,
                    "end_line": 730,
                    "name": "mount",
                    "type": "method",
                },
            }
        ]


class FakeLlamaProvider:
    def is_available(self):
        return True, "Configured"

    def generate_answer(self, question, retrieved_chunks, temperature=0.1):
        return {
            "success": True,
            "answer": "HTTPAdapter is mounted to prefixes using Session.mount [src/requests/sessions.py:L700-730].",
            "model": "llama-3.3-70b-versatile",
            "latency_ms": 120.0,
            "prompt_tokens": 150,
            "completion_tokens": 35,
            "error": None,
        }

    def investigate_bug(self, error_report, retrieved_chunks, temperature=0.1):
        return {
            "success": True,
            "answer": "The error occurs because adapter is missing. Proposed fix: mount an HTTPAdapter.",
            "model": "llama-3.3-70b-versatile",
            "latency_ms": 140.0,
            "prompt_tokens": 180,
            "completion_tokens": 40,
            "error": None,
        }


def test_assistant_ask():
    retriever = FakeRetriever()
    provider = FakeLlamaProvider()
    assistant = CodeRAGAssistant(retriever=retriever, provider=provider)

    res = assistant.ask("How are adapters mounted?")
    assert res["success"]
    assert "src/requests/sessions.py:L700-730" in res["answer"]
    assert len(res["retrieved_chunks"]) == 1


def test_assistant_bug_investigation():
    retriever = FakeRetriever()
    provider = FakeLlamaProvider()
    assistant = CodeRAGAssistant(retriever=retriever, provider=provider)

    traceback_text = """
    Traceback (most recent call last):
      File "test.py", line 12, in <module>
        s.send(req)
      File "src/requests/sessions.py", line 740, in send
        adapter = self.get_adapter(url=request.url)
    requests.exceptions.InvalidSchema: No connection adapters were found for 'ftp://'
    """

    res = assistant.investigate_bug(traceback_text)
    assert res["success"]
    assert "InvalidSchema" in res["search_query"] or "get_adapter" in res["search_query"]
    assert "Proposed fix" in res["diagnosis"]

