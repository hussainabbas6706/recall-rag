"""Persistent conversation, message, and active-vault storage."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Literal, Protocol
from uuid import UUID, uuid4

from app.config import get_settings
from app.models import (
    ChatCitation,
    ChatMessageMetadata,
    ConversationDetail,
    ConversationSummary,
    StoredChatMessage,
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def derive_conversation_title(query: str, max_length: int = 60) -> str:
    """Build a concise single-line conversation title from a user query."""
    collapsed = " ".join(query.split())
    if not collapsed:
        return "New chat"
    if len(collapsed) <= max_length:
        return collapsed
    return f"{collapsed[: max_length - 1].rstrip()}…"


@dataclass(frozen=True)
class StoredVaultState:
    """Persisted last-selected vault identifier and path."""

    vault_id: UUID
    path: Path


class ConversationStore(Protocol):
    """Storage interface for conversations, messages, and active vault state."""

    def save_active_vault(self, vault_id: UUID, vault_path: Path) -> None: ...

    def get_active_vault(self) -> StoredVaultState | None: ...

    def clear_active_vault(self) -> None: ...

    def create_conversation(
        self,
        collection_name: str,
        title: str | None = None,
        conversation_id: UUID | None = None,
    ) -> ConversationSummary: ...

    def list_conversations(self, collection_name: str) -> list[ConversationSummary]: ...

    def get_conversation(
        self,
        conversation_id: UUID,
        collection_name: str,
    ) -> ConversationDetail | None: ...

    def rename_conversation(
        self,
        conversation_id: UUID,
        collection_name: str,
        title: str,
    ) -> ConversationSummary | None: ...

    def delete_conversation(
        self,
        conversation_id: UUID,
        collection_name: str,
    ) -> bool: ...

    def update_conversation_summary(
        self,
        conversation_id: UUID,
        collection_name: str,
        summary: str,
        summary_message_count: int,
    ) -> bool: ...

    def add_message(
        self,
        conversation_id: UUID,
        collection_name: str,
        role: Literal["user", "assistant"],
        content: str,
        citations: list[ChatCitation] | None = None,
        metadata: ChatMessageMetadata | None = None,
    ) -> StoredChatMessage: ...


class SqliteConversationStore:
    """SQLite-backed implementation of ConversationStore for local persistence."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = RLock()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path, timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                -- DELETE mode avoids -wal/-shm sidecars that trigger disk I/O errors in OneDrive folders.
                PRAGMA journal_mode = DELETE;

                CREATE TABLE IF NOT EXISTS vault_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    vault_id TEXT NOT NULL,
                    vault_path TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    collection_name TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT,
                    summary_message_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conversations_collection_updated
                    ON conversations (collection_name, updated_at DESC);

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations (id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation_seq
                    ON messages (conversation_id, seq ASC);
                """
            )
            convo_columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(conversations)").fetchall()
            }
            if "summary_message_count" not in convo_columns:
                conn.execute(
                    "ALTER TABLE conversations ADD COLUMN summary_message_count INTEGER NOT NULL DEFAULT 0"
                )
            msg_columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(messages)").fetchall()
            }
            if "metadata_json" not in msg_columns:
                conn.execute("ALTER TABLE messages ADD COLUMN metadata_json TEXT")

    def save_active_vault(self, vault_id: UUID, vault_path: Path) -> None:
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vault_state (id, vault_id, vault_path, updated_at)
                VALUES (1, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    vault_id = excluded.vault_id,
                    vault_path = excluded.vault_path,
                    updated_at = excluded.updated_at
                """,
                (str(vault_id), str(vault_path), now),
            )

    def get_active_vault(self) -> StoredVaultState | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT vault_id, vault_path FROM vault_state WHERE id = 1"
            ).fetchone()
        if row is None:
            return None
        try:
            return StoredVaultState(
                vault_id=UUID(row["vault_id"]),
                path=Path(row["vault_path"]),
            )
        except (TypeError, ValueError):
            return None

    def clear_active_vault(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM vault_state WHERE id = 1")

    def create_conversation(
        self,
        collection_name: str,
        title: str | None = None,
        conversation_id: UUID | None = None,
    ) -> ConversationSummary:
        target_id = conversation_id or uuid4()
        now = _utc_now_iso()
        clean_title = derive_conversation_title(title or "")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, collection_name, title, summary, created_at, updated_at)
                VALUES (?, ?, ?, NULL, ?, ?)
                """,
                (str(target_id), collection_name, clean_title, now, now),
            )
        return ConversationSummary(
            id=target_id,
            title=clean_title,
            created_at=now,
            updated_at=now,
            message_count=0,
        )

    def list_conversations(self, collection_name: str) -> list[ConversationSummary]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.collection_name = ?
                GROUP BY c.id
                ORDER BY c.updated_at DESC, c.rowid DESC
                """,
                (collection_name,),
            ).fetchall()
        return [
            ConversationSummary(
                id=UUID(row["id"]),
                title=row["title"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                message_count=int(row["message_count"]),
            )
            for row in rows
        ]

    def get_conversation(
        self,
        conversation_id: UUID,
        collection_name: str,
    ) -> ConversationDetail | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, title, summary, summary_message_count, created_at, updated_at
                FROM conversations
                WHERE id = ? AND collection_name = ?
                """,
                (str(conversation_id), collection_name),
            ).fetchone()
            if row is None:
                return None
            message_rows = conn.execute(
                """
                SELECT id, role, content, citations_json, metadata_json, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY seq ASC
                """,
                (str(conversation_id),),
            ).fetchall()

        messages = [self._row_to_message(msg_row) for msg_row in message_rows]
        return ConversationDetail(
            id=UUID(row["id"]),
            title=row["title"],
            summary=row["summary"],
            summary_message_count=int(row["summary_message_count"] or 0),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            message_count=len(messages),
            messages=messages,
        )

    def rename_conversation(
        self,
        conversation_id: UUID,
        collection_name: str,
        title: str,
    ) -> ConversationSummary | None:
        clean_title = " ".join(title.split())
        if not clean_title:
            raise ValueError("Conversation title cannot be empty.")
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE id = ? AND collection_name = ?
                """,
                (clean_title, now, str(conversation_id), collection_name),
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.id = ?
                GROUP BY c.id
                """,
                (str(conversation_id),),
            ).fetchone()
        if row is None:
            return None
        return ConversationSummary(
            id=UUID(row["id"]),
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            message_count=int(row["message_count"]),
        )

    def delete_conversation(
        self,
        conversation_id: UUID,
        collection_name: str,
    ) -> bool:
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM conversations WHERE id = ? AND collection_name = ?",
                (str(conversation_id), collection_name),
            )
            return cursor.rowcount > 0

    def update_conversation_summary(
        self,
        conversation_id: UUID,
        collection_name: str,
        summary: str,
        summary_message_count: int,
    ) -> bool:
        clean_summary = summary.strip()
        if not clean_summary:
            return False
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE conversations
                SET summary = ?, summary_message_count = ?
                WHERE id = ? AND collection_name = ?
                """,
                (clean_summary, max(0, summary_message_count), str(conversation_id), collection_name),
            )
            return cursor.rowcount > 0

    def add_message(
        self,
        conversation_id: UUID,
        collection_name: str,
        role: Literal["user", "assistant"],
        content: str,
        citations: list[ChatCitation] | None = None,
        metadata: ChatMessageMetadata | None = None,
    ) -> StoredChatMessage:
        message_id = uuid4()
        now = _utc_now_iso()
        serialized_citations = json.dumps(
            [citation.model_dump() for citation in (citations or [])]
        )
        serialized_metadata = (
            json.dumps(metadata.model_dump()) if metadata is not None else None
        )
        with self._lock, self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND collection_name = ?",
                (str(conversation_id), collection_name),
            ).fetchone()
            if exists is None:
                raise KeyError(f"Conversation {conversation_id} not found for collection.")

            next_seq_row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM messages WHERE conversation_id = ?",
                (str(conversation_id),),
            ).fetchone()
            next_seq = int(next_seq_row["next_seq"])

            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, seq, role, content, citations_json, metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(message_id),
                    str(conversation_id),
                    next_seq,
                    role,
                    content,
                    serialized_citations,
                    serialized_metadata,
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, str(conversation_id)),
            )

        return StoredChatMessage(
            id=message_id,
            role=role,
            content=content,
            citations=list(citations or []),
            metadata=metadata,
            created_at=now,
        )

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> StoredChatMessage:
        citations: list[ChatCitation] = []
        try:
            raw_citations = json.loads(row["citations_json"])
            if isinstance(raw_citations, list):
                citations = [ChatCitation.model_validate(item) for item in raw_citations]
        except (TypeError, ValueError):
            citations = []

        metadata: ChatMessageMetadata | None = None
        raw_metadata_str = row["metadata_json"]
        if raw_metadata_str:
            try:
                raw_metadata = json.loads(raw_metadata_str)
                if isinstance(raw_metadata, dict):
                    metadata = ChatMessageMetadata.model_validate(raw_metadata)
            except (TypeError, ValueError):
                metadata = None

        return StoredChatMessage(
            id=UUID(row["id"]),
            role=row["role"],
            content=row["content"],
            citations=citations,
            metadata=metadata,
            created_at=row["created_at"],
        )


_store_lock = RLock()
_store_instance: SqliteConversationStore | None = None
_store_db_path: Path | None = None


def get_conversation_store() -> SqliteConversationStore:
    """Return the cached ConversationStore configured by settings.database_path."""
    global _store_instance, _store_db_path
    settings = get_settings()
    configured_path = Path(getattr(settings, "database_path", Path("data/recall.db"))).resolve()
    with _store_lock:
        if _store_instance is None or _store_db_path != configured_path:
            _store_instance = SqliteConversationStore(configured_path)
            _store_db_path = configured_path
        return _store_instance


def reset_conversation_store() -> None:
    """Reset the cached store instance (primarily for test isolation)."""
    global _store_instance, _store_db_path
    with _store_lock:
        _store_instance = None
        _store_db_path = None

