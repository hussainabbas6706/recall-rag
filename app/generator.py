"""Answer generation supporting Google Gemini and Groq chat models."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings
from app.models import ModelOption

logger = logging.getLogger(__name__)

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    provider: Literal["gemini", "groq"]


SUPPORTED_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(id="gemini-3.5-flash-lite", label="Gemini 3.5 Flash-Lite", provider="gemini"),
    ModelSpec(id="gemini-3.5-flash", label="Gemini 3.5 Flash", provider="gemini"),
    ModelSpec(id="openai/gpt-oss-120b", label="GPT-OSS 120B (Groq)", provider="groq"),
    ModelSpec(id="openai/gpt-oss-20b", label="GPT-OSS 20B (Groq)", provider="groq"),
    ModelSpec(id="qwen/qwen3.8-27b", label="Qwen 3.8 27B (Groq)", provider="groq"),
)

_MODEL_BY_ID: dict[str, ModelSpec] = {spec.id: spec for spec in SUPPORTED_MODELS}


def _provider_configured(provider: Literal["gemini", "groq"]) -> bool:
    settings = get_settings()
    if provider == "gemini":
        return bool(settings.gemini_api_key)
    return bool(settings.groq_api_key)


def list_available_models() -> tuple[list[ModelOption], str]:
    """Return selectable model options and the configured default model ID."""
    default_model = get_settings().answer_model
    options = [
        ModelOption(
            id=spec.id,
            label=spec.label,
            provider=spec.provider,
            configured=_provider_configured(spec.provider),
            is_default=spec.id == default_model,
        )
        for spec in SUPPORTED_MODELS
    ]
    return options, default_model


def resolve_model_spec(model_name: str | None = None) -> ModelSpec:
    """Resolve an optional model ID against the allowlist (falling back to settings.answer_model)."""
    target_id = (model_name or get_settings().answer_model).strip()
    spec = _MODEL_BY_ID.get(target_id)
    if spec is None:
        supported = ", ".join(item.id for item in SUPPORTED_MODELS)
        raise ValueError(f"Unsupported model '{target_id}'. Choose one of: {supported}.")
    return spec


def get_chat_model(
    api_key: str | None = None,
    model_name: str | None = None,
) -> BaseChatModel:
    """Return an initialized ChatGoogleGenerativeAI instance.

    Raises:
        ValueError: If no Gemini API key is provided or configured.
    """
    settings = get_settings()
    key = api_key if api_key is not None else settings.gemini_api_key
    if not key:
        raise ValueError("GEMINI_API_KEY is not configured. Please set it in your .env file.")

    target_model = (model_name or settings.answer_model).strip()
    return ChatGoogleGenerativeAI(
        model=target_model,
        google_api_key=key,
        temperature=0.0,
        max_retries=2,
    )


def _get_groq_api_key(api_key: str | None = None) -> str:
    key = api_key if api_key is not None else get_settings().groq_api_key
    if not key:
        raise ValueError("GROQ_API_KEY is not configured. Please set it in your .env file.")
    return key


def _extract_raw_text(response: object) -> str:
    """Extract raw text from a LangChain message/chunk without stripping whitespace."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and "text" in part:
                parts.append(str(part["text"]))
        return "".join(parts)
    return str(content)


def extract_response_text(response: object) -> str:
    """Extract clean text from a LangChain chat model response payload."""
    return _extract_raw_text(response).strip()


def _format_groq_http_error(response: httpx.Response) -> str:
    try:
        data = response.json()
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return f"Groq API error (HTTP {response.status_code}): {err['message']}"
    except ValueError:
        pass
    return f"Groq API error (HTTP {response.status_code})."


def _build_groq_messages(
    prompt: str,
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": prompt})
    return messages


def _build_langchain_input(
    prompt: str,
    system_prompt: str | None = None,
) -> str | list[SystemMessage | HumanMessage]:
    if system_prompt and system_prompt.strip():
        return [
            SystemMessage(content=system_prompt.strip()),
            HumanMessage(content=prompt),
        ]
    return prompt


def _invoke_groq(
    prompt: str,
    model_id: str,
    *,
    system_prompt: str | None = None,
    api_key: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> str:
    key = _get_groq_api_key(api_key)
    started = perf_counter()
    try:
        with httpx.Client(timeout=60.0, transport=transport) as client:
            response = client.post(
                GROQ_CHAT_COMPLETIONS_URL,
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model_id,
                    "messages": _build_groq_messages(prompt, system_prompt),
                    "temperature": 0.0,
                },
            )
    finally:
        logger.info(
            "timing stage=generation.groq model=%s duration_ms=%.2f",
            model_id,
            (perf_counter() - started) * 1000,
        )

    if response.status_code >= 400:
        raise RuntimeError(_format_groq_http_error(response))

    data = response.json()
    choices = data.get("choices") or []
    content = choices[0].get("message", {}).get("content", "") if choices else ""
    clean_answer = str(content).strip()
    if not clean_answer:
        raise ValueError("Chat model returned an empty response.")
    return clean_answer


def _stream_groq(
    prompt: str,
    model_id: str,
    *,
    system_prompt: str | None = None,
    api_key: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> Iterator[str]:
    key = _get_groq_api_key(api_key)
    started = perf_counter()
    emitted_non_whitespace = False
    try:
        with (
            httpx.Client(timeout=60.0, transport=transport) as client,
            client.stream(
                "POST",
                GROQ_CHAT_COMPLETIONS_URL,
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model_id,
                    "messages": _build_groq_messages(prompt, system_prompt),
                    "temperature": 0.0,
                    "stream": True,
                },
            ) as response,
        ):
            if response.status_code >= 400:
                response.read()
                raise RuntimeError(_format_groq_http_error(response))

            for raw_line in response.iter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    event = json.loads(payload)
                except ValueError:
                    continue
                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {}).get("content")
                if not delta:
                    continue
                text = str(delta)
                if text.strip():
                    emitted_non_whitespace = True
                yield text
    finally:
        logger.info(
            "timing stage=generation.groq_stream model=%s duration_ms=%.2f",
            model_id,
            (perf_counter() - started) * 1000,
        )

    if not emitted_non_whitespace:
        raise ValueError("Chat model returned an empty response.")


def generate_answer(
    prompt: str,
    model: BaseChatModel | None = None,
    model_name: str | None = None,
    system_prompt: str | None = None,
) -> str:
    """Generate an answer from a pre-built RAG prompt.

    Args:
        prompt: The user-content prompt string from build_rag_messages()/build_rag_prompt().
        model: Optional initialized chat model (useful for testing/mocking).
        model_name: Optional model ID from SUPPORTED_MODELS.
        system_prompt: Optional trusted system instruction sent in the system role.
    """
    clean_prompt = prompt.strip()
    if not clean_prompt:
        raise ValueError("Prompt cannot be empty.")

    if model is None:
        spec = resolve_model_spec(model_name)
        if spec.provider == "groq":
            return _invoke_groq(clean_prompt, spec.id, system_prompt=system_prompt)
        chat_model = get_chat_model(model_name=spec.id)
    else:
        chat_model = model

    generation_started = perf_counter()
    try:
        response = chat_model.invoke(_build_langchain_input(clean_prompt, system_prompt))
    finally:
        logger.info(
            "timing stage=generation.gemini duration_ms=%.2f",
            (perf_counter() - generation_started) * 1000,
        )

    clean_answer = extract_response_text(response)
    if not clean_answer:
        raise ValueError("Chat model returned an empty response.")
    return clean_answer


def stream_answer(
    prompt: str,
    model: BaseChatModel | None = None,
    model_name: str | None = None,
    system_prompt: str | None = None,
) -> Iterator[str]:
    """Stream answer deltas from a pre-built RAG prompt."""
    clean_prompt = prompt.strip()
    if not clean_prompt:
        raise ValueError("Prompt cannot be empty.")

    if model is None:
        spec = resolve_model_spec(model_name)
        if spec.provider == "groq":
            yield from _stream_groq(clean_prompt, spec.id, system_prompt=system_prompt)
            return
        chat_model = get_chat_model(model_name=spec.id)
    else:
        chat_model = model

    generation_started = perf_counter()
    emitted_non_whitespace = False
    try:
        for chunk in chat_model.stream(_build_langchain_input(clean_prompt, system_prompt)):
            text = _extract_raw_text(chunk)
            if not text:
                continue
            if text.strip():
                emitted_non_whitespace = True
            yield text
    finally:
        logger.info(
            "timing stage=generation.gemini_stream duration_ms=%.2f",
            (perf_counter() - generation_started) * 1000,
        )

    if not emitted_non_whitespace:
        raise ValueError("Chat model returned an empty response.")
