"""FastAPI entrypoint for Recall."""

import ipaddress
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from time import perf_counter
from typing import Annotated, Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse

from app.agui import (
    build_evidence_items,
    build_evidence_snapshot,
    format_sse_event,
    run_error,
    run_finished,
    run_started,
    state_snapshot,
    step_finished,
    step_started,
    text_message_content,
    text_message_end,
    text_message_start,
)
from app.config import get_settings
from app.context import (
    contextualize_query,
    maybe_summarize_conversation,
    select_prompt_context,
)
from app.generator import (
    generate_answer,
    list_available_models,
    resolve_model_spec,
    stream_answer,
)
from app.hybrid import get_bm25_index_for_collection, reciprocal_rank_fusion
from app.indexing import index_vault_incrementally
from app.ingest import list_vault_entries
from app.models import (
    ChatCitation,
    ChatMessage,
    ChatMessageMetadata,
    ChatRequest,
    ChatResponse,
    ConversationCreateRequest,
    ConversationDetail,
    ConversationListResponse,
    ConversationSummary,
    ConversationUpdateRequest,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    ModelListResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
    VaultResponse,
    VaultSelectionResponse,
)
from app.prompt import (
    INSUFFICIENT_CONTEXT_ANSWER,
    build_rag_messages,
    sort_results_sequentially,
)
from app.reranker import rerank_search_results
from app.scoped_retrieval import (
    MAX_SCOPED_CONTEXT_CHARS,
    parse_explicit_reference,
    retrieve_heading_scoped_chunks,
)
from app.storage import derive_conversation_title, get_conversation_store
from app.vault_picker import choose_vault_directory
from app.vault_session import SelectedVault, collection_name_for_vault, vault_session
from app.vectorstore import get_qdrant_client, search_chunks

logger = logging.getLogger(__name__)
_app_logger = logging.getLogger("app")
_app_logger.setLevel(logging.INFO)
if not _app_logger.handlers:
    _log_handler = logging.StreamHandler()
    _log_handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s - %(message)s"))
    _app_logger.addHandler(_log_handler)
EXPLICIT_TARGET_UNRESOLVED_ANSWER = (
    "I couldn't find that source in the indexed notes or it could not be resolved uniquely. "
    "Please check the filename and heading."
)

app = FastAPI(
    title="Recall",
    version="0.1.0",
    description="Search and chat with an Obsidian vault, with grounded citations.",
)


@app.middleware("http")
async def log_request_duration(request: Request, call_next):
    started = perf_counter()
    response = None
    try:
        response = await call_next(request)
        return response
    finally:
        logger.info(
            "timing stage=request.total method=%s path=%s status_code=%d duration_ms=%.2f",
            request.method,
            request.url.path,
            response.status_code if response is not None else 500,
            (perf_counter() - started) * 1000,
        )


def require_local_application(request: Request) -> None:
    """Restrict folder selection and selected-vault operations to loopback clients."""
    client = request.client
    if client is None:
        raise HTTPException(
            status_code=403,
            detail="This operation is available only from the local Recall app.",
        )
    try:
        if not ipaddress.ip_address(client.host).is_loopback:
            raise HTTPException(
                status_code=403,
                detail="This operation is available only from the local Recall app.",
            )
    except ValueError as error:
        raise HTTPException(
            status_code=403,
            detail="This operation is available only from the local Recall app.",
        ) from error

    origin = request.headers.get("origin")
    if origin:
        try:
            parsed_origin = urlsplit(origin)
        except ValueError as error:
            raise HTTPException(
                status_code=403,
                detail="This operation is available only from the local Recall app.",
            ) from error
        hostname = parsed_origin.hostname
        is_local_origin = hostname == "localhost"
        if hostname:
            try:
                is_local_origin = is_local_origin or ipaddress.ip_address(hostname).is_loopback
            except ValueError:
                pass
        if parsed_origin.scheme not in {"http", "https"} or not is_local_origin:
            raise HTTPException(
                status_code=403,
                detail="This operation is available only from the local Recall app.",
            )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Confirm that the API process is running."""
    return HealthResponse()


@app.get("/models", response_model=ModelListResponse)
def get_models(request: Request) -> ModelListResponse:
    """List selectable answer models and whether each provider key is configured."""
    require_local_application(request)
    models, default_model = list_available_models()
    return ModelListResponse(models=models, default_model=default_model)


@app.get("/vault", response_model=VaultResponse)
def get_vault(request: Request) -> VaultResponse:
    """List folders and Markdown files in the configured vault."""
    require_local_application(request)
    try:
        entries = list_vault_entries(get_settings().vault_path)
    except (FileNotFoundError, NotADirectoryError) as error:
        raise HTTPException(
            status_code=400,
            detail="The configured vault path is missing or is not a directory.",
        ) from error

    return VaultResponse(entries=entries)


def _is_vault_indexed(vault_path) -> bool:
    """Return True if the vault's Qdrant collection exists and contains at least one chunk."""
    try:
        collection_name = collection_name_for_vault(vault_path)
        client = get_qdrant_client()
        if not client.collection_exists(collection_name=collection_name):
            return False
        return client.count(collection_name=collection_name, exact=False).count > 0
    except Exception as error:  # noqa: BLE001
        logger.debug("Could not inspect Qdrant index state: %s", error)
        return False


def _require_selected_vault(vault_id: UUID) -> SelectedVault:
    selection = vault_session.resolve(vault_id)
    if selection is None:
        raise HTTPException(
            status_code=409,
            detail="This vault selection is no longer active. Select the vault again.",
        )
    return selection


def _persist_chat_turn(
    *,
    collection_name: str,
    existing_conversation: ConversationDetail | None,
    query: str,
    answer: str,
    citations: list[ChatCitation],
    metadata: ChatMessageMetadata | None = None,
    background_tasks: BackgroundTasks | None = None,
    new_conversation_id: UUID | None = None,
) -> ChatResponse:
    try:
        store = get_conversation_store()
        if existing_conversation is None:
            created = store.create_conversation(
                collection_name=collection_name,
                title=derive_conversation_title(query),
                conversation_id=new_conversation_id,
            )
            conversation_id = created.id
        else:
            conversation_id = existing_conversation.id
            if not existing_conversation.messages and existing_conversation.title == "New chat":
                store.rename_conversation(
                    conversation_id=conversation_id,
                    collection_name=collection_name,
                    title=derive_conversation_title(query),
                )
        store.add_message(conversation_id, collection_name, "user", query)
        store.add_message(
            conversation_id,
            collection_name,
            "assistant",
            answer,
            citations,
            metadata=metadata,
        )
    except Exception as error:
        logger.exception("Failed to persist chat turn")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save conversation: {error}",
        ) from error
    if background_tasks is not None:
        background_tasks.add_task(
            maybe_summarize_conversation,
            conversation_id,
            collection_name,
        )
    return ChatResponse(answer=answer, citations=citations, conversation_id=conversation_id)


@dataclass
class _RetrievedChatContext:
    route: str
    retrieval_query: str | None
    ordered_results: list[SearchResult]
    context_note: str | None
    early_answer: str | None
    retrieval_total_ms: float
    sparse_rrf_ms: float
    rerank_ms: float


def _resolve_chat_context(
    payload: ChatRequest,
) -> tuple[str, ConversationDetail | None, str | None, list[ChatMessage]]:
    selection = _require_selected_vault(payload.vault_id)
    collection_name = collection_name_for_vault(selection.path)

    existing_conversation: ConversationDetail | None = None
    if payload.conversation_id is not None:
        existing_conversation = get_conversation_store().get_conversation(
            payload.conversation_id,
            collection_name=collection_name,
        )
        if existing_conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found for the active vault.",
            )

    if existing_conversation is not None and existing_conversation.messages:
        conversation_summary, history = select_prompt_context(
            existing_conversation.messages,
            summary=existing_conversation.summary,
            summary_message_count=existing_conversation.summary_message_count,
        )
    else:
        conversation_summary, history = select_prompt_context(payload.history)

    return collection_name, existing_conversation, conversation_summary, history


def _iter_chat_retrieval(
    payload: ChatRequest,
    *,
    collection_name: str,
    history: list[ChatMessage],
    conversation_summary: str | None,
) -> Iterator[tuple[str, Any]]:
    """Run routing, contextualization, hybrid retrieval, and reranking, yielding AG-UI steps."""
    context_note = None
    retrieval_started = perf_counter()
    route = "vector"
    retrieval_query: str | None = payload.query
    sparse_rrf_ms = 0.0
    rerank_ms = 0.0
    try:
        client = get_qdrant_client()
        explicit_reference = parse_explicit_reference(payload.query)
        if explicit_reference is not None:
            route = "scoped"
            retrieval_query = None
            file_reference, heading_reference = explicit_reference
            yield ("event", step_started("retrieve"))
            scoped_results = retrieve_heading_scoped_chunks(
                client=client,
                collection_name=collection_name,
                file_reference=file_reference,
                heading_reference=heading_reference,
            )
            yield ("event", step_finished("retrieve"))
            if scoped_results is None:
                yield (
                    "result",
                    _RetrievedChatContext(
                        route=route,
                        retrieval_query=None,
                        ordered_results=[],
                        context_note=None,
                        early_answer=EXPLICIT_TARGET_UNRESOLVED_ANSWER,
                        retrieval_total_ms=(perf_counter() - retrieval_started) * 1000,
                        sparse_rrf_ms=0.0,
                        rerank_ms=0.0,
                    ),
                )
                return
            if sum(len(result.chunk.content) for result in scoped_results) > MAX_SCOPED_CONTEXT_CHARS:
                context_note = (
                    "Only part of the explicitly requested section fit in the context. "
                    "Do not claim the section is complete or infer omitted content."
                )
            results = scoped_results
        else:
            yield ("event", step_started("contextualize"))
            retrieval_query = contextualize_query(
                payload.query,
                history,
                summary=conversation_summary,
            )
            yield ("event", step_finished("contextualize"))

            settings = get_settings()
            candidates_k = (
                max(payload.top_k, settings.rerank_candidates_k)
                if settings.enable_reranker
                else payload.top_k
            )
            yield ("event", step_started("retrieve"))
            dense_candidates = search_chunks(
                client=client,
                collection_name=collection_name,
                query=retrieval_query,
                top_k=candidates_k,
                score_threshold=payload.score_threshold,
            )
            candidates = dense_candidates
            if settings.enable_hybrid_search and dense_candidates:
                route = "hybrid"
                sparse_started = perf_counter()
                try:
                    bm25_index = get_bm25_index_for_collection(client, collection_name)
                    sparse_candidates = bm25_index.search(
                        retrieval_query, top_k=settings.sparse_top_k
                    )
                    if sparse_candidates:
                        candidates = reciprocal_rank_fusion(
                            [dense_candidates, sparse_candidates],
                            k=settings.rrf_k,
                            top_k=candidates_k,
                        )
                except Exception as e:  # noqa: BLE001
                    logger.warning("Sparse retrieval failed: %s; using dense candidates", e)
                finally:
                    sparse_rrf_ms = (perf_counter() - sparse_started) * 1000
            yield ("event", step_finished("retrieve"))

            if settings.enable_reranker and candidates:
                yield ("event", step_started("rerank"))
                rerank_started = perf_counter()
                results = rerank_search_results(
                    query=retrieval_query,
                    results=candidates,
                    top_k=payload.top_k,
                )
                rerank_ms = (perf_counter() - rerank_started) * 1000
                yield ("event", step_finished("rerank"))
            else:
                results = candidates[:payload.top_k]
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to query vectorstore: {error}",
        ) from error

    retrieval_total_ms = (perf_counter() - retrieval_started) * 1000
    if not results:
        logger.info(
            "timing stage=chat.pipeline route=%s retrieval_total_ms=%.2f sparse_rrf_ms=%.2f "
            "rerank_ms=%.2f prompt_ms=0.00 result_count=0",
            route,
            retrieval_total_ms,
            sparse_rrf_ms,
            rerank_ms,
        )
        yield (
            "result",
            _RetrievedChatContext(
                route=route,
                retrieval_query=retrieval_query,
                ordered_results=[],
                context_note=None,
                early_answer=INSUFFICIENT_CONTEXT_ANSWER,
                retrieval_total_ms=retrieval_total_ms,
                sparse_rrf_ms=sparse_rrf_ms,
                rerank_ms=rerank_ms,
            ),
        )
        return

    ordered_results = sort_results_sequentially(results)
    yield (
        "result",
        _RetrievedChatContext(
            route=route,
            retrieval_query=retrieval_query,
            ordered_results=ordered_results,
            context_note=context_note,
            early_answer=None,
            retrieval_total_ms=retrieval_total_ms,
            sparse_rrf_ms=sparse_rrf_ms,
            rerank_ms=rerank_ms,
        ),
    )


def _build_citations(ordered_results: list[SearchResult]) -> list[ChatCitation]:
    return [
        ChatCitation(
            reference=reference,
            source_path=result.chunk.source_path,
            heading_path=result.chunk.heading_path,
        )
        for reference, result in enumerate(ordered_results, start=1)
    ]


def _build_message_metadata(
    retrieved: _RetrievedChatContext,
    *,
    include_evidence: bool,
) -> ChatMessageMetadata:
    return ChatMessageMetadata(
        route=retrieved.route,
        retrieval_query=retrieved.retrieval_query,
        evidence=build_evidence_items(retrieved.ordered_results) if include_evidence else [],
    )


@app.get("/vault/selection", response_model=VaultSelectionResponse)
def get_vault_selection(request: Request) -> VaultSelectionResponse | Response:
    """Return the active vault selection, restoring from local storage if needed."""
    require_local_application(request)
    store = get_conversation_store()
    selection = vault_session.current()
    if selection is None:
        stored = store.get_active_vault()
        if stored is None:
            return Response(status_code=204)
        selection = vault_session.restore(stored.vault_id, stored.path)
        if selection is None:
            store.clear_active_vault()
            return Response(status_code=204)
    if vault_session.resolve(selection.vault_id) is None:
        vault_session.clear()
        store.clear_active_vault()
        return Response(status_code=204)
    try:
        entries = list_vault_entries(selection.path)
    except (OSError, ValueError) as error:
        vault_session.clear()
        store.clear_active_vault()
        raise HTTPException(
            status_code=409,
            detail="The selected vault is no longer available. Select it again.",
        ) from error
    return VaultSelectionResponse(
        vault_id=selection.vault_id,
        name=selection.name,
        entries=entries,
        is_indexed=_is_vault_indexed(selection.path),
    )


@app.post("/vault/select", response_model=VaultSelectionResponse)
def select_vault(request: Request) -> VaultSelectionResponse | Response:
    """Open the local OS folder chooser and select a vault for this backend session."""
    require_local_application(request)
    try:
        selected_path = choose_vault_directory()
    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=(
                "The native folder chooser is unavailable. Run Recall on the desktop "
                "where the vault folder is stored."
            ),
        ) from error

    if selected_path is None:
        return Response(status_code=204)

    try:
        selection, entries = vault_session.select(selected_path)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(
            status_code=400,
            detail="The selected folder is unavailable or is not a readable directory.",
        ) from error

    get_conversation_store().save_active_vault(selection.vault_id, selection.path)
    return VaultSelectionResponse(
        vault_id=selection.vault_id,
        name=selection.name,
        entries=entries,
        is_indexed=_is_vault_indexed(selection.path),
    )


@app.get("/conversations", response_model=ConversationListResponse)
def list_conversations(
    request: Request,
    vault_id: Annotated[UUID, Query(description="Active vault identifier")],
) -> ConversationListResponse:
    """List saved conversation threads for the active vault, newest first."""
    require_local_application(request)
    selection = _require_selected_vault(vault_id)
    collection_name = collection_name_for_vault(selection.path)
    conversations = get_conversation_store().list_conversations(collection_name)
    return ConversationListResponse(conversations=conversations)


@app.post("/conversations", response_model=ConversationSummary, status_code=201)
def create_conversation(
    payload: ConversationCreateRequest,
    request: Request,
) -> ConversationSummary:
    """Create a new empty conversation thread scoped to the active vault."""
    require_local_application(request)
    selection = _require_selected_vault(payload.vault_id)
    collection_name = collection_name_for_vault(selection.path)
    return get_conversation_store().create_conversation(
        collection_name=collection_name,
        title=payload.title,
    )


@app.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(
    conversation_id: UUID,
    request: Request,
    vault_id: Annotated[UUID, Query(description="Active vault identifier")],
) -> ConversationDetail:
    """Fetch a conversation thread and its ordered messages for the active vault."""
    require_local_application(request)
    selection = _require_selected_vault(vault_id)
    collection_name = collection_name_for_vault(selection.path)
    conversation = get_conversation_store().get_conversation(conversation_id, collection_name)
    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found for the active vault.",
        )
    return conversation


@app.patch("/conversations/{conversation_id}", response_model=ConversationSummary)
def rename_conversation(
    conversation_id: UUID,
    payload: ConversationUpdateRequest,
    request: Request,
) -> ConversationSummary:
    """Rename a conversation thread belonging to the active vault."""
    require_local_application(request)
    selection = _require_selected_vault(payload.vault_id)
    collection_name = collection_name_for_vault(selection.path)
    try:
        updated = get_conversation_store().rename_conversation(
            conversation_id=conversation_id,
            collection_name=collection_name,
            title=payload.title,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if updated is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found for the active vault.",
        )
    return updated


@app.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(
    conversation_id: UUID,
    request: Request,
    vault_id: Annotated[UUID, Query(description="Active vault identifier")],
) -> Response:
    """Delete a conversation thread and all of its stored messages."""
    require_local_application(request)
    selection = _require_selected_vault(vault_id)
    collection_name = collection_name_for_vault(selection.path)
    deleted = get_conversation_store().delete_conversation(conversation_id, collection_name)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found for the active vault.",
        )
    return Response(status_code=204)


@app.post("/ingest", response_model=IngestResponse)
def ingest_vault(payload: IngestRequest, request: Request) -> IngestResponse:
    """Discover, chunk, and index Markdown notes into Qdrant."""
    require_local_application(request)
    selection = vault_session.resolve(payload.vault_id)
    if selection is None:
        raise HTTPException(
            status_code=409,
            detail="This vault selection is no longer active. Select the vault again.",
        )

    try:
        client = get_qdrant_client()
        indexing = index_vault_incrementally(
            client=client,
            collection_name=collection_name_for_vault(selection.path),
            vault_path=selection.path,
        )
    except (FileNotFoundError, NotADirectoryError) as error:
        raise HTTPException(
            status_code=400,
            detail="The selected vault path is missing or is not a directory.",
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to index chunks into Qdrant: {error}",
        ) from error

    return IngestResponse(
        status="partial" if indexing.failures else "indexed",
        files_found=indexing.files_found,
        chunks_created=indexing.chunks_indexed,
        chunks_indexed=indexing.chunks_indexed,
        files_indexed=indexing.files_indexed,
        files_updated=indexing.files_updated,
        files_unchanged=indexing.files_unchanged,
        files_deleted=indexing.files_deleted,
        failures=[
            {"source_path": failure.source_path, "reason": failure.reason}
            for failure in indexing.failures
        ],
        message=(
            f"Discovered {indexing.files_found} notes: {indexing.files_indexed} new, "
            f"{indexing.files_updated} updated, {indexing.files_unchanged} unchanged, "
            f"{indexing.files_deleted} deleted; indexed {indexing.chunks_indexed} chunks, "
            f"{len(indexing.failures)} failed for vault '{selection.name}'."
        ),
    )


@app.post("/search", response_model=SearchResponse)
def search_vault(payload: SearchRequest, request: Request) -> SearchResponse:
    """Search indexed Markdown chunks by semantic similarity."""
    require_local_application(request)
    selection = vault_session.resolve(payload.vault_id)
    if selection is None:
        raise HTTPException(
            status_code=409,
            detail="This vault selection is no longer active. Select the vault again.",
        )
    collection_name = collection_name_for_vault(selection.path)
    try:
        client = get_qdrant_client()
        settings = get_settings()
        candidates_k = max(payload.top_k, settings.rerank_candidates_k) if settings.enable_reranker else payload.top_k
        candidates = search_chunks(
            client=client,
            collection_name=collection_name,
            query=payload.query,
            top_k=candidates_k,
            score_threshold=payload.score_threshold,
        )
        if settings.enable_reranker and candidates:
            results = rerank_search_results(
                query=payload.query,
                results=candidates,
                top_k=payload.top_k,
            )
        else:
            results = candidates[:payload.top_k]
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to query vectorstore: {error}",
        ) from error

    return SearchResponse(query=payload.query, results=results)


@app.post("/chat", response_model=ChatResponse)
def chat_with_vault(
    payload: ChatRequest,
    request: Request,
    background_tasks: BackgroundTasks,
) -> ChatResponse:
    """Retrieve relevant notes and generate an answer with source references."""
    require_local_application(request)
    collection_name, existing_conversation, conversation_summary, history = _resolve_chat_context(
        payload
    )

    retrieved: _RetrievedChatContext | None = None
    for kind, value in _iter_chat_retrieval(
        payload,
        collection_name=collection_name,
        history=history,
        conversation_summary=conversation_summary,
    ):
        if kind == "result":
            retrieved = value

    assert retrieved is not None
    if retrieved.early_answer is not None:
        return _persist_chat_turn(
            collection_name=collection_name,
            existing_conversation=existing_conversation,
            query=payload.query,
            answer=retrieved.early_answer,
            citations=[],
            metadata=_build_message_metadata(retrieved, include_evidence=False),
            background_tasks=background_tasks,
        )

    prompt_started = perf_counter()
    system_prompt, prompt = build_rag_messages(
        payload.query,
        retrieved.ordered_results,
        history=history,
        context_note=retrieved.context_note,
        conversation_summary=conversation_summary,
    )
    prompt_ms = (perf_counter() - prompt_started) * 1000
    logger.info(
        "timing stage=chat.pipeline route=%s retrieval_total_ms=%.2f sparse_rrf_ms=%.2f "
        "rerank_ms=%.2f prompt_ms=%.2f result_count=%d prompt_chars=%d",
        retrieved.route,
        retrieved.retrieval_total_ms,
        retrieved.sparse_rrf_ms,
        retrieved.rerank_ms,
        prompt_ms,
        len(retrieved.ordered_results),
        len(system_prompt) + len(prompt),
    )

    if payload.model is not None:
        try:
            resolve_model_spec(payload.model)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    try:
        answer = generate_answer(
            prompt,
            model_name=payload.model,
            system_prompt=system_prompt,
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate answer: {error}",
        ) from error

    if INSUFFICIENT_CONTEXT_ANSWER in answer:
        return _persist_chat_turn(
            collection_name=collection_name,
            existing_conversation=existing_conversation,
            query=payload.query,
            answer=INSUFFICIENT_CONTEXT_ANSWER,
            citations=[],
            metadata=_build_message_metadata(retrieved, include_evidence=False),
            background_tasks=background_tasks,
        )

    citations = _build_citations(retrieved.ordered_results)
    return _persist_chat_turn(
        collection_name=collection_name,
        existing_conversation=existing_conversation,
        query=payload.query,
        answer=answer,
        citations=citations,
        metadata=_build_message_metadata(retrieved, include_evidence=True),
        background_tasks=background_tasks,
    )


@app.post("/chat/stream")
def chat_with_vault_stream(
    payload: ChatRequest,
    request: Request,
    background_tasks: BackgroundTasks,
) -> StreamingResponse:
    """Stream retrieval progress, shared evidence state, and answer deltas as AG-UI SSE events."""
    require_local_application(request)
    if payload.model is not None:
        try:
            resolve_model_spec(payload.model)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    collection_name, existing_conversation, conversation_summary, history = _resolve_chat_context(
        payload
    )

    target_conversation_id = (
        existing_conversation.id if existing_conversation is not None else uuid4()
    )
    thread_id = str(target_conversation_id)
    run_id = str(uuid4())
    message_id = str(uuid4())

    def event_stream() -> Iterator[str]:
        started = perf_counter()
        status_code = 200
        try:
            yield format_sse_event(run_started(thread_id=thread_id, run_id=run_id))

            retrieved: _RetrievedChatContext | None = None
            for kind, value in _iter_chat_retrieval(
                payload,
                collection_name=collection_name,
                history=history,
                conversation_summary=conversation_summary,
            ):
                if kind == "event":
                    yield format_sse_event(value)
                elif kind == "result":
                    retrieved = value

            assert retrieved is not None
            if retrieved.early_answer is not None:
                yield format_sse_event(
                    state_snapshot(
                        build_evidence_snapshot(
                            route=retrieved.route,
                            retrieval_query=retrieved.retrieval_query,
                            citations=[],
                            ordered_results=[],
                        )
                    )
                )
                yield format_sse_event(text_message_start(message_id=message_id))
                yield format_sse_event(
                    text_message_content(message_id=message_id, delta=retrieved.early_answer)
                )
                yield format_sse_event(text_message_end(message_id=message_id))
                _persist_chat_turn(
                    collection_name=collection_name,
                    existing_conversation=existing_conversation,
                    query=payload.query,
                    answer=retrieved.early_answer,
                    citations=[],
                    metadata=_build_message_metadata(retrieved, include_evidence=False),
                    background_tasks=background_tasks,
                    new_conversation_id=target_conversation_id,
                )
                yield format_sse_event(run_finished(thread_id=thread_id, run_id=run_id))
                return

            prompt_started = perf_counter()
            system_prompt, prompt = build_rag_messages(
                payload.query,
                retrieved.ordered_results,
                history=history,
                context_note=retrieved.context_note,
                conversation_summary=conversation_summary,
            )
            prompt_ms = (perf_counter() - prompt_started) * 1000
            logger.info(
                "timing stage=chat.pipeline route=%s retrieval_total_ms=%.2f sparse_rrf_ms=%.2f "
                "rerank_ms=%.2f prompt_ms=%.2f result_count=%d prompt_chars=%d",
                retrieved.route,
                retrieved.retrieval_total_ms,
                retrieved.sparse_rrf_ms,
                retrieved.rerank_ms,
                prompt_ms,
                len(retrieved.ordered_results),
                len(system_prompt) + len(prompt),
            )

            citations = _build_citations(retrieved.ordered_results)
            yield format_sse_event(
                state_snapshot(
                    build_evidence_snapshot(
                        route=retrieved.route,
                        retrieval_query=retrieved.retrieval_query,
                        citations=citations,
                        ordered_results=retrieved.ordered_results,
                    )
                )
            )

            yield format_sse_event(step_started("generate"))
            yield format_sse_event(text_message_start(message_id=message_id))
            chunks: list[str] = []
            for delta in stream_answer(
                prompt,
                model_name=payload.model,
                system_prompt=system_prompt,
            ):
                chunks.append(delta)
                yield format_sse_event(text_message_content(message_id=message_id, delta=delta))
            yield format_sse_event(text_message_end(message_id=message_id))
            yield format_sse_event(step_finished("generate"))

            answer = "".join(chunks).strip()
            if not answer:
                raise ValueError("Chat model returned an empty response.")

            has_evidence = True
            if INSUFFICIENT_CONTEXT_ANSWER in answer:
                answer = INSUFFICIENT_CONTEXT_ANSWER
                citations = []
                has_evidence = False
                yield format_sse_event(
                    state_snapshot(
                        build_evidence_snapshot(
                            route=retrieved.route,
                            retrieval_query=retrieved.retrieval_query,
                            citations=[],
                            ordered_results=[],
                        )
                    )
                )

            _persist_chat_turn(
                collection_name=collection_name,
                existing_conversation=existing_conversation,
                query=payload.query,
                answer=answer,
                citations=citations,
                metadata=_build_message_metadata(retrieved, include_evidence=has_evidence),
                background_tasks=background_tasks,
                new_conversation_id=target_conversation_id,
            )
            yield format_sse_event(run_finished(thread_id=thread_id, run_id=run_id))
        except HTTPException as error:
            status_code = error.status_code
            yield format_sse_event(
                run_error(str(error.detail), code=f"HTTP_{error.status_code}")
            )
        except Exception as error:
            status_code = 500
            logger.exception("AG-UI chat stream failed")
            yield format_sse_event(run_error(str(error)))
        finally:
            logger.info(
                "timing stage=chat.stream status_code=%d duration_ms=%.2f",
                status_code,
                (perf_counter() - started) * 1000,
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
        background=background_tasks,
    )
