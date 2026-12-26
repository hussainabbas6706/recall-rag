"""Minimal AG-UI event constructors and Server-Sent Events (SSE) formatting."""

from __future__ import annotations

import json
from typing import Any

from app.models import ChatCitation, ChatEvidenceItem, SearchResult


def format_sse_event(event: dict[str, Any]) -> str:
    """Serialize an AG-UI event dict as an SSE data frame."""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def run_started(thread_id: str, run_id: str) -> dict[str, Any]:
    return {"type": "RUN_STARTED", "threadId": thread_id, "runId": run_id}


def run_finished(thread_id: str, run_id: str) -> dict[str, Any]:
    return {"type": "RUN_FINISHED", "threadId": thread_id, "runId": run_id}


def run_error(message: str, code: str = "STREAM_ERROR") -> dict[str, Any]:
    return {"type": "RUN_ERROR", "message": message, "code": code}


def step_started(step_name: str) -> dict[str, Any]:
    return {"type": "STEP_STARTED", "stepName": step_name}


def step_finished(step_name: str) -> dict[str, Any]:
    return {"type": "STEP_FINISHED", "stepName": step_name}


def state_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {"type": "STATE_SNAPSHOT", "snapshot": snapshot}


def text_message_start(message_id: str, role: str = "assistant") -> dict[str, Any]:
    return {"type": "TEXT_MESSAGE_START", "messageId": message_id, "role": role}


def text_message_content(message_id: str, delta: str) -> dict[str, Any]:
    return {"type": "TEXT_MESSAGE_CONTENT", "messageId": message_id, "delta": delta}


def text_message_end(message_id: str) -> dict[str, Any]:
    return {"type": "TEXT_MESSAGE_END", "messageId": message_id}


def build_evidence_items(
    ordered_results: list[SearchResult],
    *,
    excerpt_limit: int = 320,
) -> list[ChatEvidenceItem]:
    """Extract compact excerpt and score entries matching numbered citations."""
    items: list[ChatEvidenceItem] = []
    for reference, result in enumerate(ordered_results, start=1):
        text = " ".join(result.chunk.content.split())
        if len(text) > excerpt_limit:
            text = f"{text[: excerpt_limit - 1].rstrip()}…"
        items.append(
            ChatEvidenceItem(
                reference=reference,
                source_path=result.chunk.source_path,
                heading_path=result.chunk.heading_path,
                score=round(float(result.score), 4),
                excerpt=text,
            )
        )
    return items


def build_evidence_snapshot(
    *,
    route: str,
    retrieval_query: str | None,
    citations: list[ChatCitation],
    ordered_results: list[SearchResult],
    excerpt_limit: int = 320,
) -> dict[str, Any]:
    """Build the shared UI state snapshot describing retrieval route and cited evidence."""
    evidence_items = build_evidence_items(ordered_results, excerpt_limit=excerpt_limit)
    return {
        "route": route,
        "retrievalQuery": retrieval_query,
        "citations": [citation.model_dump() for citation in citations],
        "evidence": [item.model_dump() for item in evidence_items],
    }

