"""Tests for conversation context management: query rewriting and rolling summaries."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.context import (
    RECENT_HISTORY_LIMIT,
    SUMMARY_TRIGGER_OVERFLOW,
    contextualize_query,
    maybe_summarize_conversation,
    needs_contextualization,
    select_prompt_context,
)
from app.main import app
from app.models import ChatMessage, Chunk, SearchResult
from app.storage import get_conversation_store
from app.vault_session import collection_name_for_vault

client = TestClient(app, client=("127.0.0.1", 50000))


def test_needs_contextualization_detects_pronouns_followups_and_short_queries() -> None:
    history = [ChatMessage(role="user", content="Tell me about Recall architecture.")]

    assert needs_contextualization("Tell me about Recall architecture.", []) is False
    assert needs_contextualization(
        "What are the core retrieval components used in the architecture notes?",
        history,
    ) is False

    assert needs_contextualization("How does it handle sparse search?", history) is True
    assert needs_contextualization("And what database stores vectors?", history) is True
    assert needs_contextualization("Code freeze date?", history) is True
    assert needs_contextualization("What is recall", history) is False
    assert needs_contextualization("What is it?", history) is True
    assert needs_contextualization("Explain BM25", history) is False


def test_contextualize_query_skips_llm_when_standalone() -> None:
    history = [ChatMessage(role="user", content="Tell me about Recall.")]
    mock_model = MagicMock()

    result = contextualize_query(
        "List every heading inside the project-plan architecture section",
        history,
        model=mock_model,
    )

    assert result == "List every heading inside the project-plan architecture section"
    mock_model.invoke.assert_not_called()


def test_contextualize_query_rewrites_followup_with_model_and_strips_quotes() -> None:
    history = [
        ChatMessage(role="user", content="How does Recall retrieve notes?"),
        ChatMessage(role="assistant", content="It combines Qdrant dense vectors with BM25."),
    ]
    mock_model = MagicMock()
    mock_model.invoke.return_value = SimpleNamespace(
        content='"How does Recall rank hybrid search candidates?"\n'
    )

    result = contextualize_query(
        "How does it rank them?",
        history,
        summary="Discussed Recall retrieval.",
        model=mock_model,
    )

    assert result == "How does Recall rank hybrid search candidates?"
    mock_model.invoke.assert_called_once()
    rewrite_prompt = mock_model.invoke.call_args.args[0]
    assert "Discussed Recall retrieval." in rewrite_prompt
    assert "How does it rank them?" in rewrite_prompt


def test_contextualize_query_falls_back_to_user_turns_without_assistant_bloat() -> None:
    history = [
        ChatMessage(role="user", content="Tell me about Recall vector storage."),
        ChatMessage(role="assistant", content="BLOATED_ASSISTANT_ESSAY_TEXT"),
    ]
    mock_model = MagicMock()
    mock_model.invoke.side_effect = RuntimeError("API unavailable")

    result = contextualize_query("What port does it use?", history, model=mock_model)

    assert "Tell me about Recall vector storage." in result
    assert "What port does it use?" in result
    assert "BLOATED_ASSISTANT_ESSAY_TEXT" not in result


def test_select_prompt_context_bounds_recent_window_and_keeps_summary() -> None:
    messages = [
        ChatMessage(role="user" if i % 2 == 0 else "assistant", content=f"msg-{i}")
        for i in range(12)
    ]

    summary, window = select_prompt_context(
        messages,
        summary="Summary of messages 0..5.",
        summary_message_count=6,
    )

    assert summary == "Summary of messages 0..5."
    assert [m.content for m in window] == [f"msg-{i}" for i in range(6, 12)]


def test_select_prompt_context_bridges_unsummarized_older_messages() -> None:
    messages = [
        ChatMessage(role="user" if i % 2 == 0 else "assistant", content=f"msg-{i}")
        for i in range(8)
    ]

    summary, window = select_prompt_context(
        messages,
        summary=None,
        summary_message_count=0,
    )

    assert summary is None
    assert [m.content for m in window] == [f"msg-{i}" for i in range(8)]


def test_maybe_summarize_conversation_incremental_triggers_and_updates() -> None:
    store = get_conversation_store()
    convo = store.create_conversation("col_ctx", title="Long chat")
    threshold = RECENT_HISTORY_LIMIT + SUMMARY_TRIGGER_OVERFLOW

    # Below threshold (threshold - 1 messages): should not summarize
    for i in range(threshold - 1):
        store.add_message(
            convo.id,
            "col_ctx",
            "user" if i % 2 == 0 else "assistant",
            f"Turn content {i}",
        )
    mock_model = MagicMock()
    assert maybe_summarize_conversation(convo.id, "col_ctx", model=mock_model) is False
    mock_model.invoke.assert_not_called()

    # Cross threshold (10 messages total: 4 older, 6 recent)
    store.add_message(convo.id, "col_ctx", "assistant", "Turn content 9")
    mock_model.invoke.return_value = SimpleNamespace(content="Summary of turns 0-3.")
    assert maybe_summarize_conversation(convo.id, "col_ctx", model=mock_model) is True

    detail = store.get_conversation(convo.id, "col_ctx")
    assert detail is not None
    assert detail.summary == "Summary of turns 0-3."
    assert detail.summary_message_count == 4

    # Add 4 more messages (14 total: 4..7 become unsummarized overflow) -> folds prior summary
    for i in range(10, 14):
        store.add_message(
            convo.id,
            "col_ctx",
            "user" if i % 2 == 0 else "assistant",
            f"Turn content {i}",
        )
    mock_model.invoke.return_value = SimpleNamespace(content="Summary of turns 0-7.")
    assert maybe_summarize_conversation(convo.id, "col_ctx", model=mock_model) is True

    second_detail = store.get_conversation(convo.id, "col_ctx")
    assert second_detail is not None
    assert second_detail.summary == "Summary of turns 0-7."
    assert second_detail.summary_message_count == 8
    assert "Summary of turns 0-3." in mock_model.invoke.call_args.args[0]


def test_chat_uses_contextualized_query_for_hybrid_search_and_includes_summary(
    selected_fixture_vault,
) -> None:
    store = get_conversation_store()
    collection_name = collection_name_for_vault(selected_fixture_vault.path)
    convo = store.create_conversation(collection_name, title="Recall architecture")
    for i in range(8):
        store.add_message(
            convo.id,
            collection_name,
            "user" if i % 2 == 0 else "assistant",
            f"Prior message {i}",
        )
    store.update_conversation_summary(
        convo.id,
        collection_name,
        summary="Earlier turns covered Recall embeddings and Qdrant.",
        summary_message_count=2,
    )

    results = [
        SearchResult(
            chunk=Chunk(
                source_path="projects/recall.md",
                heading_path=["Recall", "Stack"],
                chunk_index=0,
                content="Recall uses FastAPI and Qdrant.",
            ),
            score=0.91,
        )
    ]
    fake_bm25 = MagicMock()
    fake_bm25.search.return_value = results

    with (
        patch("app.main.contextualize_query", return_value="Recall Qdrant port number") as rewrite,
        patch("app.main.search_chunks", return_value=results) as dense_search,
        patch("app.main.get_bm25_index_for_collection", return_value=fake_bm25),
        patch("app.main.rerank_search_results", return_value=results) as rerank,
        patch("app.main.generate_answer", return_value="It uses port 6333 [1].") as generate,
        patch("app.main.maybe_summarize_conversation") as bg_summarize,
    ):
        response = client.post(
            "/chat",
            json={
                "vault_id": str(selected_fixture_vault.vault_id),
                "conversation_id": str(convo.id),
                "query": "What port does it use?",
            },
        )

    assert response.status_code == 200
    rewrite.assert_called_once()
    assert dense_search.call_args.kwargs["query"] == "Recall Qdrant port number"
    fake_bm25.search.assert_called_once()
    assert fake_bm25.search.call_args.args[0] == "Recall Qdrant port number"
    assert rerank.call_args.kwargs["query"] == "Recall Qdrant port number"

    prompt = generate.call_args.args[0]
    assert "--- CONVERSATION SUMMARY ---" in prompt
    assert "Earlier turns covered Recall embeddings and Qdrant." in prompt
    bg_summarize.assert_called_once_with(convo.id, collection_name)

