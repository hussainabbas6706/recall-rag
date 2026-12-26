"""Tests for the AG-UI SSE streaming endpoint (/chat/stream)."""

import json
from unittest.mock import patch
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from app.main import app
from app.models import Chunk, SearchResult
from app.prompt import INSUFFICIENT_CONTEXT_ANSWER
from app.storage import get_conversation_store
from app.vault_session import collection_name_for_vault

client = TestClient(app, client=("127.0.0.1", 50000))


def _parse_sse_events(body: str) -> list[dict]:
    events = []
    for line in body.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: ") :]))
    return events


def _result(
    source_path: str,
    heading_path: list[str],
    content: str,
    score: float = 0.9,
    chunk_index: int = 0,
) -> SearchResult:
    return SearchResult(
        chunk=Chunk(
            source_path=source_path,
            heading_path=heading_path,
            chunk_index=chunk_index,
            content=content,
        ),
        score=score,
    )


def test_chat_stream_emits_agui_events_and_persists_conversation(selected_fixture_vault) -> None:
    results = [
        _result(
            "projects/recall.md",
            ["Recall", "Architecture"],
            "Recall combines Qdrant dense search and BM25 sparse search.",
            score=0.92,
        )
    ]

    with (
        patch("app.main.search_chunks", return_value=results),
        patch("app.main.rerank_search_results", return_value=results),
        patch("app.main.stream_answer", return_value=iter(["Recall ", "uses Qdrant [1]."])),
        client.stream(
            "POST",
            "/chat/stream",
            json={
                "vault_id": str(selected_fixture_vault.vault_id),
                "query": "How does Recall retrieve notes?",
            },
        ) as response,
    ):
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())

    events = _parse_sse_events(body)
    types = [event["type"] for event in events]
    assert types == [
        "RUN_STARTED",
        "STEP_STARTED",
        "STEP_FINISHED",
        "STEP_STARTED",
        "STEP_FINISHED",
        "STEP_STARTED",
        "STEP_FINISHED",
        "STATE_SNAPSHOT",
        "STEP_STARTED",
        "TEXT_MESSAGE_START",
        "TEXT_MESSAGE_CONTENT",
        "TEXT_MESSAGE_CONTENT",
        "TEXT_MESSAGE_END",
        "STEP_FINISHED",
        "RUN_FINISHED",
    ]

    run_start = events[0]
    thread_id = UUID(run_start["threadId"])
    assert events[-1]["threadId"] == run_start["threadId"]
    assert events[-1]["runId"] == run_start["runId"]

    snapshot = next(e["snapshot"] for e in events if e["type"] == "STATE_SNAPSHOT")
    assert snapshot["route"] in {"vector", "hybrid"}
    assert snapshot["citations"] == [
        {
            "reference": 1,
            "source_path": "projects/recall.md",
            "heading_path": ["Recall", "Architecture"],
        }
    ]
    assert len(snapshot["evidence"]) == 1
    assert "Qdrant dense search" in snapshot["evidence"][0]["excerpt"]

    deltas = [e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT"]
    assert "".join(deltas) == "Recall uses Qdrant [1]."

    collection_name = collection_name_for_vault(selected_fixture_vault.path)
    saved = get_conversation_store().get_conversation(thread_id, collection_name)
    assert saved is not None
    assert saved.title == "How does Recall retrieve notes?"
    assert [m.role for m in saved.messages] == ["user", "assistant"]
    assert saved.messages[1].content == "Recall uses Qdrant [1]."
    assert len(saved.messages[1].citations) == 1
    assert saved.messages[1].metadata is not None
    assert saved.messages[1].metadata.route == snapshot["route"]
    assert len(saved.messages[1].metadata.evidence) == 1
    assert "Qdrant dense search" in saved.messages[1].metadata.evidence[0].excerpt
    assert saved.messages[1].metadata.evidence[0].score == 0.92


def test_chat_stream_scoped_route_skips_contextualize_and_rerank(selected_fixture_vault) -> None:
    results = [_result("notes/goals.md", ["Launch"], "Code freeze is Friday.")]

    with (
        patch("app.main.retrieve_heading_scoped_chunks", return_value=results),
        patch("app.main.stream_answer", return_value=iter(["Code freeze is Friday [1]."])),
        client.stream(
            "POST",
            "/chat/stream",
            json={
                "vault_id": str(selected_fixture_vault.vault_id),
                "query": "What is in the 'Launch' section in `goals.md`?",
            },
        ) as response,
    ):
        assert response.status_code == 200
        events = _parse_sse_events("".join(response.iter_text()))

    steps = [(e["type"], e["stepName"]) for e in events if e["type"].startswith("STEP_")]
    assert steps == [
        ("STEP_STARTED", "retrieve"),
        ("STEP_FINISHED", "retrieve"),
        ("STEP_STARTED", "generate"),
        ("STEP_FINISHED", "generate"),
    ]
    snapshot = next(e["snapshot"] for e in events if e["type"] == "STATE_SNAPSHOT")
    assert snapshot["route"] == "scoped"
    assert snapshot["retrievalQuery"] is None


def test_chat_stream_clears_citations_on_insufficient_context(selected_fixture_vault) -> None:
    results = [_result("notes/a.md", ["A"], "Unrelated text.", score=0.3)]

    with (
        patch("app.main.search_chunks", return_value=results),
        patch("app.main.rerank_search_results", return_value=results),
        patch("app.main.stream_answer", return_value=iter([INSUFFICIENT_CONTEXT_ANSWER])),
        client.stream(
            "POST",
            "/chat/stream",
            json={
                "vault_id": str(selected_fixture_vault.vault_id),
                "query": "What is the capital of Mars?",
            },
        ) as response,
    ):
        assert response.status_code == 200
        events = _parse_sse_events("".join(response.iter_text()))

    snapshots = [e["snapshot"] for e in events if e["type"] == "STATE_SNAPSHOT"]
    assert len(snapshots) == 2
    assert len(snapshots[0]["citations"]) == 1
    assert snapshots[-1]["citations"] == []
    assert snapshots[-1]["evidence"] == []

    thread_id = UUID(events[0]["threadId"])
    collection_name = collection_name_for_vault(selected_fixture_vault.path)
    saved = get_conversation_store().get_conversation(thread_id, collection_name)
    assert saved is not None
    assert saved.messages[1].content == INSUFFICIENT_CONTEXT_ANSWER
    assert saved.messages[1].citations == []
    assert saved.messages[1].metadata is not None
    assert saved.messages[1].metadata.evidence == []


def test_chat_stream_no_results_emits_fallback_without_calling_llm(selected_fixture_vault) -> None:
    with (
        patch("app.main.search_chunks", return_value=[]),
        patch("app.main.stream_answer") as mock_stream,
        client.stream(
            "POST",
            "/chat/stream",
            json={
                "vault_id": str(selected_fixture_vault.vault_id),
                "query": "Unindexed topic",
            },
        ) as response,
    ):
        assert response.status_code == 200
        events = _parse_sse_events("".join(response.iter_text()))

    mock_stream.assert_not_called()
    deltas = [e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT"]
    assert "".join(deltas) == INSUFFICIENT_CONTEXT_ANSWER
    assert events[-1]["type"] == "RUN_FINISHED"


def test_chat_stream_mid_stream_error_emits_run_error_without_persisting(
    selected_fixture_vault,
) -> None:
    results = [_result("notes/a.md", ["A"], "Some note.")]

    def failing_stream(
        _prompt: str,
        model_name: str | None = None,
        system_prompt: str | None = None,
    ):
        _ = (model_name, system_prompt)
        yield "Partial "
        raise RuntimeError("Gemini connection lost")

    with (
        patch("app.main.search_chunks", return_value=results),
        patch("app.main.rerank_search_results", return_value=results),
        patch("app.main.stream_answer", side_effect=failing_stream),
        client.stream(
            "POST",
            "/chat/stream",
            json={
                "vault_id": str(selected_fixture_vault.vault_id),
                "query": "Stream failure test",
            },
        ) as response,
    ):
        assert response.status_code == 200
        events = _parse_sse_events("".join(response.iter_text()))

    assert events[-1]["type"] == "RUN_ERROR"
    assert "Gemini connection lost" in events[-1]["message"]
    collection_name = collection_name_for_vault(selected_fixture_vault.path)
    assert get_conversation_store().list_conversations(collection_name) == []


def test_chat_stream_validates_vault_and_conversation_before_streaming(
    selected_fixture_vault,
) -> None:
    bad_vault = client.post(
        "/chat/stream",
        json={"vault_id": str(uuid4()), "query": "Wrong vault"},
    )
    assert bad_vault.status_code == 409

    missing_convo = client.post(
        "/chat/stream",
        json={
            "vault_id": str(selected_fixture_vault.vault_id),
            "conversation_id": str(uuid4()),
            "query": "Missing thread",
        },
    )
    assert missing_convo.status_code == 404
