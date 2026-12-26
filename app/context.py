"""Conversation context management: follow-up query rewriting and rolling summaries."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from time import perf_counter
from uuid import UUID

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import get_settings
from app.generator import extract_response_text, get_chat_model
from app.models import ChatMessage, StoredChatMessage
from app.storage import get_conversation_store

logger = logging.getLogger(__name__)

RECENT_HISTORY_LIMIT = 6
SUMMARY_TRIGGER_OVERFLOW = 4

_PRONOUN_PATTERN = re.compile(
    r"\b(it|its|they|them|their|theirs|this|that|these|those|he|she|his|her|there|former|latter)\b",
    re.IGNORECASE,
)
_FOLLOWUP_PREFIXES = (
    "and ",
    "also ",
    "what about",
    "how about",
    "tell me more",
    "explain more",
    "elaborate",
    "why",
    "when",
    "where",
    "who",
    "which one",
    "the first",
    "the second",
)
_STANDALONE_QUESTION_PREFIXES = (
    "what is ",
    "what are ",
    "who is ",
    "who are ",
    "define ",
    "explain ",
    "summarize ",
    "list ",
)


def needs_contextualization(query: str, history: Sequence[ChatMessage]) -> bool:
    """Return True when a follow-up query likely depends on prior conversation context."""
    if not history:
        return False
    clean = query.strip()
    if not clean:
        return False
    lowered = clean.lower()
    if _PRONOUN_PATTERN.search(clean):
        return True
    if any(lowered.startswith(prefix) for prefix in _FOLLOWUP_PREFIXES):
        return True
    if any(lowered.startswith(prefix) for prefix in _STANDALONE_QUESTION_PREFIXES):
        return False
    return len(clean.split()) <= 4


def _fallback_contextual_query(query: str, history: Sequence[ChatMessage]) -> str:
    """Build a compact retrieval query from recent user turns without verbose assistant replies."""
    recent_user_turns = [
        msg.content.strip()
        for msg in history
        if msg.role == "user" and msg.content.strip()
    ][-2:]
    parts = [turn for turn in recent_user_turns if turn.casefold() != query.casefold()]
    parts.append(query)
    return " ".join(parts)


def contextualize_query(
    query: str,
    history: Sequence[ChatMessage],
    *,
    summary: str | None = None,
    model: BaseChatModel | None = None,
) -> str:
    """Rewrite an ambiguous follow-up question into a standalone search query.

    Returns the original query unchanged when no prior context is needed. Falls back
    deterministically to recent user-turn context when no LLM API key is configured
    or if rewriting fails.
    """
    clean_query = query.strip()
    if not clean_query or not needs_contextualization(clean_query, history):
        return clean_query

    chat_model = model
    if chat_model is None:
        if not get_settings().gemini_api_key:
            return _fallback_contextual_query(clean_query, history)
        try:
            chat_model = get_chat_model()
        except ValueError:
            return _fallback_contextual_query(clean_query, history)

    recent_turns = "\n".join(
        f"{msg.role.title()}: {msg.content.strip()[:500]}" for msg in history[-4:]
    )
    summary_section = (
        f"Conversation summary:\n{summary.strip()}\n\n"
        if summary and summary.strip()
        else ""
    )
    rewrite_prompt = (
        "Rewrite the follow-up question below into one self-contained search query "
        "for retrieving notes from a personal Markdown vault.\n"
        "Preserve exact technical terms, filenames, and proper nouns from the conversation. "
        "If the question is already standalone or introduces a new topic unrelated to the "
        "conversation, return it verbatim unchanged. "
        "Do NOT answer the question. Return ONLY the rewritten query on a single line.\n\n"
        f"{summary_section}"
        f"Recent messages:\n{recent_turns}\n\n"
        f"Follow-up question: {clean_query}\n"
        "Standalone search query:"
    )

    started = perf_counter()
    try:
        rewritten = extract_response_text(chat_model.invoke(rewrite_prompt))
        single_line = " ".join(rewritten.splitlines()).strip().strip('"').strip("'")
        if single_line:
            logger.info(
                "timing stage=context.rewrite duration_ms=%.2f original_chars=%d rewritten_chars=%d",
                (perf_counter() - started) * 1000,
                len(clean_query),
                len(single_line),
            )
            return single_line
    except Exception as error:  # noqa: BLE001
        logger.warning("Query contextualization failed (%s); using fallback query", error)

    return _fallback_contextual_query(clean_query, history)


def select_prompt_context(
    messages: Sequence[StoredChatMessage | ChatMessage],
    *,
    summary: str | None = None,
    summary_message_count: int = 0,
    recent_limit: int = RECENT_HISTORY_LIMIT,
) -> tuple[str | None, list[ChatMessage]]:
    """Select bounded verbatim history plus any persisted summary for prompt assembly."""
    normalized = [
        ChatMessage(role=message.role, content=message.content)
        for message in messages
    ]
    clean_summary = summary.strip() if summary and summary.strip() else None

    if len(normalized) <= recent_limit:
        return clean_summary, normalized

    older_end = len(normalized) - recent_limit
    safe_summarized_count = max(0, min(summary_message_count, older_end))
    # Keep unsummarized older messages (up to recent_limit) until background summary catches up.
    bridge_start = max(safe_summarized_count, older_end - SUMMARY_TRIGGER_OVERFLOW)
    window = normalized[bridge_start:]
    return clean_summary, window


def summarize_conversation(
    existing_summary: str | None,
    messages_to_summarize: Sequence[StoredChatMessage | ChatMessage],
    *,
    model: BaseChatModel | None = None,
) -> str | None:
    """Produce an updated concise summary merging existing summary with older turns."""
    if not messages_to_summarize:
        return existing_summary

    chat_model = model
    if chat_model is None:
        if not get_settings().gemini_api_key:
            return None
        chat_model = get_chat_model()

    turns_text = "\n".join(
        f"{msg.role.title()}: {msg.content.strip()[:800]}"
        for msg in messages_to_summarize
    )
    prior = (
        f"Existing summary:\n{existing_summary.strip()}\n\n"
        if existing_summary and existing_summary.strip()
        else ""
    )
    summary_prompt = (
        "Update the running summary of a conversation between a user and their notes assistant. "
        "Keep key topics, project/file names, decisions, and unanswered questions concise (under 150 words). "
        "Write factual prose only—do not add disclaimers or citations.\n\n"
        f"{prior}"
        f"Newer turns to fold into the summary:\n{turns_text}\n\n"
        "Updated summary:"
    )
    summary_text = extract_response_text(chat_model.invoke(summary_prompt))
    return summary_text or None


def maybe_summarize_conversation(
    conversation_id: UUID,
    collection_name: str,
    *,
    recent_limit: int = RECENT_HISTORY_LIMIT,
    trigger_overflow: int = SUMMARY_TRIGGER_OVERFLOW,
    model: BaseChatModel | None = None,
) -> bool:
    """Summarize older messages outside the recent window when enough overflow accumulates."""
    try:
        store = get_conversation_store()
        detail = store.get_conversation(conversation_id, collection_name=collection_name)
        if detail is None:
            return False

        target_count = len(detail.messages) - recent_limit
        if target_count - detail.summary_message_count < trigger_overflow:
            return False

        if model is None and not get_settings().gemini_api_key:
            return False

        started = perf_counter()
        messages_slice = detail.messages[detail.summary_message_count : target_count]
        updated_summary = summarize_conversation(
            detail.summary,
            messages_slice,
            model=model,
        )
        if not updated_summary:
            return False

        saved = store.update_conversation_summary(
            conversation_id=conversation_id,
            collection_name=collection_name,
            summary=updated_summary,
            summary_message_count=target_count,
        )
        logger.info(
            "timing stage=context.summarize duration_ms=%.2f summarized_count=%d saved=%s",
            (perf_counter() - started) * 1000,
            target_count,
            saved,
        )
        return saved
    except Exception as error:  # noqa: BLE001
        logger.warning("Background conversation summary failed: %s", error)
        return False

