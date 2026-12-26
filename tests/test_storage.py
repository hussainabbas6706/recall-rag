"""Tests for persistent SQLite storage, vault restoration, and conversation APIs."""

import sqlite3
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models import ChatCitation, ChatEvidenceItem, ChatMessageMetadata, Chunk, SearchResult
from app.storage import (
    SqliteConversationStore,
    derive_conversation_title,
    get_conversation_store,
)
from app.vault_session import collection_name_for_vault, vault_session

client = TestClient(app, client=("127.0.0.1", 50000))


def test_derive_conversation_title_handles_whitespace_empty_and_long_inputs() -> None:
    assert derive_conversation_title("   ") == "New chat"
    assert derive_conversation_title("  What   is   Recall? \n ") == "What is Recall?"

    long_query = "word " * 20
    title = derive_conversation_title(long_query, max_length=30)
    assert len(title) <= 30
    assert title.endswith("…")


def test_sqlite_store_persists_conversations_messages_and_survives_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "recall.db"
    store = SqliteConversationStore(db_path)

    convo = store.create_conversation("col_a", title="Project roadmap")
    store.add_message(convo.id, "col_a", "user", "When is launch?")
    citations = [
        ChatCitation(
            reference=1,
            source_path="notes/roadmap.md",
            heading_path=["Roadmap", "Q4"],
        )
    ]
    store.add_message(convo.id, "col_a", "assistant", "Launch is Friday [1].", citations)

    # Re-open against the same database file to simulate backend restart
    restarted_store = SqliteConversationStore(db_path)
    listed = restarted_store.list_conversations("col_a")
    assert len(listed) == 1
    assert listed[0].id == convo.id
    assert listed[0].title == "Project roadmap"
    assert listed[0].message_count == 2

    detail = restarted_store.get_conversation(convo.id, "col_a")
    assert detail is not None
    assert [m.role for m in detail.messages] == ["user", "assistant"]
    assert detail.messages[1].citations == citations

    # Scoped to collection_name: another vault cannot see or mutate it
    assert restarted_store.list_conversations("col_b") == []
    assert restarted_store.get_conversation(convo.id, "col_b") is None
    assert restarted_store.delete_conversation(convo.id, "col_b") is False

    renamed = restarted_store.rename_conversation(convo.id, "col_a", "Updated roadmap")
    assert renamed is not None
    assert renamed.title == "Updated roadmap"

    with pytest.raises(ValueError, match="empty"):
        restarted_store.rename_conversation(convo.id, "col_a", "   ")

    assert restarted_store.delete_conversation(convo.id, "col_a") is True
    assert restarted_store.get_conversation(convo.id, "col_a") is None
    with sqlite3.connect(db_path) as conn:
        remaining = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    assert remaining == 0


def test_sqlite_store_active_vault_round_trip_and_invalid_state(tmp_path: Path) -> None:
    db_path = tmp_path / "vault_state.db"
    store = SqliteConversationStore(db_path)
    vault_id = uuid4()
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir()

    store.save_active_vault(vault_id, vault_dir)
    restored = store.get_active_vault()
    assert restored is not None
    assert restored.vault_id == vault_id
    assert restored.path == vault_dir

    store.clear_active_vault()
    assert store.get_active_vault() is None


def test_vault_selection_restores_across_backend_session_clear(tmp_path: Path) -> None:
    vault_dir = tmp_path / "my-notes"
    vault_dir.mkdir()
    (vault_dir / "note.md").write_text("# Note\nHello", encoding="utf-8")

    with patch("app.main.choose_vault_directory", return_value=vault_dir):
        selected = client.post("/vault/select")
    assert selected.status_code == 200
    selected_id = selected.json()["vault_id"]

    # Simulate backend process restart by clearing in-memory VaultSession
    vault_session.clear()

    restored = client.get("/vault/selection")
    assert restored.status_code == 200
    assert restored.json()["vault_id"] == selected_id
    assert restored.json()["name"] == "my-notes"

    # If the vault directory disappears later, stale state is cleaned up gracefully
    (vault_dir / "note.md").unlink()
    vault_dir.rmdir()
    vault_session.clear()

    missing = client.get("/vault/selection")
    assert missing.status_code == 204
    assert get_conversation_store().get_active_vault() is None


def test_conversation_endpoints_crud_and_chat_persistence(selected_fixture_vault) -> None:
    vault_id = str(selected_fixture_vault.vault_id)

    # Create an empty thread ("New chat")
    create_resp = client.post("/conversations", json={"vault_id": vault_id})
    assert create_resp.status_code == 201
    convo_id = create_resp.json()["id"]
    assert create_resp.json()["title"] == "New chat"

    results = [
        SearchResult(
            chunk=Chunk(
                source_path="projects/recall.md",
                heading_path=["Recall", "MVP"],
                chunk_index=0,
                content="Recall uses Qdrant and FastAPI.",
            ),
            score=0.92,
        )
    ]

    with (
        patch("app.main.search_chunks", return_value=results) as search,
        patch("app.main.generate_answer", return_value="Recall uses Qdrant [1].") as generate,
    ):
        first_chat = client.post(
            "/chat",
            json={
                "vault_id": vault_id,
                "conversation_id": convo_id,
                "query": "Which database does Recall use?",
            },
        )
        assert first_chat.status_code == 200
        assert first_chat.json()["conversation_id"] == convo_id

        # Second turn without sending history from client: backend loads turn 1 from DB
        second_chat = client.post(
            "/chat",
            json={
                "vault_id": vault_id,
                "conversation_id": convo_id,
                "query": "And what framework does it use?",
            },
        )
        assert second_chat.status_code == 200
        assert "Which database does Recall use?" in search.call_args.kwargs["query"]
        assert "--- CONVERSATION HISTORY ---" in generate.call_args.args[0]

    # Auto-renamed from "New chat" to the first question
    detail_resp = client.get(f"/conversations/{convo_id}", params={"vault_id": vault_id})
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["title"] == "Which database does Recall use?"
    assert detail["message_count"] == 4
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant", "user", "assistant"]
    assert detail["messages"][1]["citations"][0]["source_path"] == "projects/recall.md"

    # Explicit rename + list + delete
    rename_resp = client.patch(
        f"/conversations/{convo_id}",
        json={"vault_id": vault_id, "title": "Recall stack"},
    )
    assert rename_resp.status_code == 200
    assert rename_resp.json()["title"] == "Recall stack"

    list_resp = client.get("/conversations", params={"vault_id": vault_id})
    assert list_resp.status_code == 200
    assert len(list_resp.json()["conversations"]) == 1

    delete_resp = client.delete(f"/conversations/{convo_id}", params={"vault_id": vault_id})
    assert delete_resp.status_code == 204
    assert client.get(f"/conversations/{convo_id}", params={"vault_id": vault_id}).status_code == 404


def test_chat_rejects_unknown_or_other_vault_conversation(
    tmp_path: Path, selected_fixture_vault
) -> None:
    other_vault = tmp_path / "other"
    other_vault.mkdir()
    other_convo = get_conversation_store().create_conversation(
        collection_name_for_vault(other_vault),
        title="Other vault chat",
    )

    with patch("app.main.search_chunks") as search:
        response = client.post(
            "/chat",
            json={
                "vault_id": str(selected_fixture_vault.vault_id),
                "conversation_id": str(other_convo.id),
                "query": "Can I read another vault's thread?",
            },
        )

    assert response.status_code == 404
    search.assert_not_called()


def test_sqlite_store_uses_delete_journal_mode(tmp_path: Path) -> None:
    db_path = tmp_path / "mode_check.db"
    SqliteConversationStore(db_path)
    with sqlite3.connect(db_path) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert str(mode).lower() == "delete"


def test_chat_returns_json_500_when_persistence_fails(selected_fixture_vault) -> None:
    results = [
        SearchResult(
            chunk=Chunk(
                source_path="projects/recall.md",
                heading_path=["Recall", "MVP"],
                chunk_index=0,
                content="Recall uses Qdrant.",
            ),
            score=0.9,
        )
    ]
    with (
        patch("app.main.search_chunks", return_value=results),
        patch("app.main.generate_answer", return_value="Recall uses Qdrant [1]."),
        patch.object(
            SqliteConversationStore,
            "create_conversation",
            side_effect=sqlite3.OperationalError("disk I/O error"),
        ),
    ):
        response = client.post(
            "/chat",
            json={
                "query": "What does Recall use?",
                "vault_id": str(selected_fixture_vault.vault_id),
            },
        )

    assert response.status_code == 500
    assert "Failed to save conversation" in response.json()["detail"]


def test_sqlite_store_persists_message_metadata_and_migrates_legacy_db(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_migrate.db"
    convo_id = str(uuid4())
    msg_id = str(uuid4())
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            f"""
            CREATE TABLE conversations (
                id TEXT PRIMARY KEY,
                collection_name TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                citations_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            );
            INSERT INTO conversations (id, collection_name, title, summary, created_at, updated_at)
            VALUES ('{convo_id}', 'col_legacy', 'Legacy chat', NULL, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            INSERT INTO messages (id, conversation_id, seq, role, content, citations_json, created_at)
            VALUES ('{msg_id}', '{convo_id}', 1, 'assistant', 'Old reply', '[]', '2026-01-01T00:00:00Z');
            """
        )

    store = SqliteConversationStore(db_path)
    detail = store.get_conversation(UUID(convo_id), "col_legacy")
    assert detail is not None
    assert len(detail.messages) == 1
    assert detail.messages[0].metadata is None

    metadata = ChatMessageMetadata(
        route="hybrid",
        retrieval_query="expanded search query",
        evidence=[
            ChatEvidenceItem(
                reference=1,
                source_path="notes/a.md",
                heading_path=["Section"],
                score=0.8765,
                excerpt="Snippet text from note.",
            )
        ],
    )
    store.add_message(
        UUID(convo_id),
        "col_legacy",
        "assistant",
        "New reply [1].",
        [ChatCitation(reference=1, source_path="notes/a.md", heading_path=["Section"])],
        metadata=metadata,
    )

    reloaded = SqliteConversationStore(db_path).get_conversation(UUID(convo_id), "col_legacy")
    assert reloaded is not None
    assert reloaded.messages[1].metadata == metadata

