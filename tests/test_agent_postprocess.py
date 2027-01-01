from rag.agent import _clean_tool_result, ask_with_tools_retry


def test_agent_tool_result_deduplicates_and_collapses_text():
    result = _clean_tool_result({"passages": [
        {"document_id": "d", "text": "BILAN    ACTIF"},
        {"document_id": "d", "text": "BILAN    ACTIF"},
    ]})
    assert len(result["passages"]) == 1
    assert result["passages"][0]["text"] == "BILAN ACTIF"


def test_groq_rate_limit_retries_with_retry_after(monkeypatch):
    import rag.agent as module

    class FakeRateLimitError(Exception):
        class Response:
            headers = {"retry-after": "0"}
        response = Response()

    monkeypatch.setattr(module, "RateLimitError", FakeRateLimitError)
    waits = []
    class FakeLLM:
        calls = 0
        def ask_with_tools(self, *args):
            self.calls += 1
            if self.calls == 1:
                raise FakeRateLimitError()
            return "ok"
    result = ask_with_tools_retry(FakeLLM(), [], [], "auto", waits.append)
    assert result == "ok"
    assert waits == [0.0]
