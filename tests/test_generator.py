"""Unit tests for multi-provider answer generation and /models API."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage, SystemMessage

from app.generator import (
    _invoke_groq,
    _stream_groq,
    generate_answer,
    get_chat_model,
    list_available_models,
    resolve_model_spec,
    stream_answer,
)
from app.main import app

client = TestClient(app, client=("127.0.0.1", 50000))


def test_get_chat_model_missing_key_raises() -> None:
    with pytest.raises(ValueError, match="GEMINI_API_KEY is not configured"):
        get_chat_model(api_key="")


def test_generate_answer_empty_prompt_raises() -> None:
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        generate_answer("   ")


def test_generate_answer_calls_model_with_prompt() -> None:
    mock_model = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Recall is a local RAG assistant. [1]"
    mock_model.invoke.return_value = mock_response

    prompt = "--- CONTEXT ---\n[1] file.md | Title\nContent\n--- QUESTION ---\nWhat is Recall?\n--- ANSWER ---"
    answer = generate_answer(prompt, model=mock_model)

    assert answer == "Recall is a local RAG assistant. [1]"
    mock_model.invoke.assert_called_once_with(prompt)


def test_generate_answer_handles_list_content() -> None:
    mock_model = MagicMock()
    mock_response = MagicMock()
    mock_response.content = ["Recall ", {"text": "is grounded."}, " [1]"]
    mock_model.invoke.return_value = mock_response

    answer = generate_answer("A valid prompt", model=mock_model)
    assert answer == "Recall is grounded. [1]"


def test_generate_answer_strips_output_whitespace() -> None:
    mock_model = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "   Cleaned answer text.   \n"
    mock_model.invoke.return_value = mock_response

    answer = generate_answer("A valid prompt", model=mock_model)
    assert answer == "Cleaned answer text."


@pytest.mark.parametrize("content", ["", "   ", [" ", {"type": "image"}]])
def test_generate_answer_rejects_empty_text_response(content) -> None:
    mock_model = MagicMock()
    mock_response = MagicMock()
    mock_response.content = content
    mock_model.invoke.return_value = mock_response

    with pytest.raises(ValueError, match="Chat model returned an empty response"):
        generate_answer("A valid prompt", model=mock_model)


def test_stream_answer_empty_prompt_raises() -> None:
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        list(stream_answer("   "))


def test_stream_answer_preserves_chunk_whitespace_and_handles_blocks() -> None:
    mock_model = MagicMock()
    c1 = MagicMock()
    c1.content = "Recall "
    c2 = MagicMock()
    c2.content = [{"text": "streams "}, {"type": "other"}]
    c3 = MagicMock()
    c3.content = ""
    c4 = MagicMock()
    c4.content = "answers [1]."
    mock_model.stream.return_value = iter([c1, c2, c3, c4])

    deltas = list(stream_answer("A valid prompt", model=mock_model))
    assert deltas == ["Recall ", "streams ", "answers [1]."]
    mock_model.stream.assert_called_once_with("A valid prompt")


def test_stream_answer_rejects_empty_stream() -> None:
    mock_model = MagicMock()
    c1 = MagicMock()
    c1.content = "   "
    c2 = MagicMock()
    c2.content = [{"type": "image"}]
    mock_model.stream.return_value = iter([c1, c2])

    with pytest.raises(ValueError, match="Chat model returned an empty response"):
        list(stream_answer("A valid prompt", model=mock_model))


def test_resolve_model_spec_accepts_known_and_rejects_unknown() -> None:
    spec = resolve_model_spec("openai/gpt-oss-120b")
    assert spec.provider == "groq"
    assert spec.id == "openai/gpt-oss-120b"

    with pytest.raises(ValueError, match="Unsupported model"):
        resolve_model_spec("unknown/fake-model")


def test_list_available_models_reports_key_presence_without_exposing_keys() -> None:
    fake_settings = SimpleNamespace(
        answer_model="gemini-3.5-flash-lite",
        gemini_api_key="super-secret-gemini",
        groq_api_key=None,
    )
    with patch("app.generator.get_settings", return_value=fake_settings):
        options, default_model = list_available_models()

    assert default_model == "gemini-3.5-flash-lite"
    by_id = {opt.id: opt for opt in options}
    assert by_id["gemini-3.5-flash-lite"].configured is True
    assert by_id["gemini-3.5-flash-lite"].is_default is True
    assert by_id["openai/gpt-oss-120b"].configured is False
    serialized = json.dumps([opt.model_dump() for opt in options])
    assert "super-secret-gemini" not in serialized


def test_invoke_groq_parses_response_and_handles_errors() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer test-groq-key"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "openai/gpt-oss-120b"
        assert body["messages"] == [{"role": "user", "content": "Hello"}]
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "  Detailed Groq answer [1].  "}}]},
        )

    answer = _invoke_groq(
        "Hello",
        "openai/gpt-oss-120b",
        api_key="test-groq-key",
        transport=httpx.MockTransport(ok_handler),
    )
    assert answer == "Detailed Groq answer [1]."

    def err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Rate limit exceeded"}})

    with pytest.raises(RuntimeError, match="HTTP 429.*Rate limit exceeded"):
        _invoke_groq(
            "Hello",
            "openai/gpt-oss-120b",
            api_key="test-groq-key",
            transport=httpx.MockTransport(err_handler),
        )

    with pytest.raises(ValueError, match="GROQ_API_KEY is not configured"):
        _invoke_groq("Hello", "openai/gpt-oss-120b", api_key="")


def test_stream_groq_yields_deltas_and_stops_at_done() -> None:
    sse_payload = (
        'data: {"choices":[{"delta":{"content":"Recall "}}]}\n\n'
        'data: {"choices":[{"delta":{}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"uses Groq [1]."}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def stream_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload.encode("utf-8"),
        )

    deltas = list(
        _stream_groq(
            "Hello",
            "qwen/qwen3.8-27b",
            api_key="test-groq-key",
            transport=httpx.MockTransport(stream_handler),
        )
    )
    assert deltas == ["Recall ", "uses Groq [1]."]


def test_models_endpoint_and_rejects_unsupported_model_on_chat_stream(
    selected_fixture_vault,
) -> None:
    models_resp = client.get("/models")
    assert models_resp.status_code == 200
    data = models_resp.json()
    assert data["default_model"]
    ids = {item["id"] for item in data["models"]}
    assert "gemini-3.5-flash-lite" in ids
    assert "openai/gpt-oss-120b" in ids

    bad_stream = client.post(
        "/chat/stream",
        json={
            "vault_id": str(selected_fixture_vault.vault_id),
            "query": "Test",
            "model": "unsupported/model",
        },
    )
    assert bad_stream.status_code == 400
    assert "Unsupported model" in bad_stream.json()["detail"]


def test_generate_answer_separates_system_and_human_messages() -> None:
    mock_model = MagicMock()
    mock_model.invoke.return_value = SimpleNamespace(content="Grounded answer [1].")

    answer = generate_answer(
        "<user_question>\nWhat is Recall?\n</user_question>",
        model=mock_model,
        system_prompt="Trusted system rules.",
    )

    assert answer == "Grounded answer [1]."
    sent_messages = mock_model.invoke.call_args.args[0]
    assert len(sent_messages) == 2
    assert isinstance(sent_messages[0], SystemMessage)
    assert sent_messages[0].content == "Trusted system rules."
    assert isinstance(sent_messages[1], HumanMessage)
    assert "<user_question>" in sent_messages[1].content


def test_invoke_and_stream_groq_send_separate_system_role() -> None:
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        if body.get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"Ok [1]."}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse.encode("utf-8"),
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Ok [1]."}}]},
        )

    transport = httpx.MockTransport(handler)
    assert (
        _invoke_groq(
            "User data",
            "openai/gpt-oss-20b",
            system_prompt="Trusted rules",
            api_key="test-key",
            transport=transport,
        )
        == "Ok [1]."
    )
    assert (
        list(
            _stream_groq(
                "User data",
                "openai/gpt-oss-20b",
                system_prompt="Trusted rules",
                api_key="test-key",
                transport=transport,
            )
        )
        == ["Ok [1]."]
    )

    assert len(captured_payloads) == 2
    for payload in captured_payloads:
        assert payload["messages"] == [
            {"role": "system", "content": "Trusted rules"},
            {"role": "user", "content": "User data"},
        ]
