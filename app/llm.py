"""LLM client: local Ollama (primary), optional OpenAI-compatible cloud fallback,
and MOCK_LLM mode. Every call asks for JSON, validates it against a Pydantic
model, retries once with the validation error, then raises so callers fall back
to deterministic behaviour."""
from __future__ import annotations

import contextvars
import json
import time
from typing import Optional, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app import config

T = TypeVar("T", bound=BaseModel)

# Per-request usage accounting for the audit record
_usage: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("llm_usage", default=None)


class LLMError(RuntimeError):
    pass


def start_usage() -> dict:
    u = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "models": [], "errors": []}
    _usage.set(u)
    return u


def _record(model: str, p: int, c: int) -> None:
    u = _usage.get()
    if u is not None:
        u["calls"] += 1
        u["prompt_tokens"] += p
        u["completion_tokens"] += c
        if model not in u["models"]:
            u["models"].append(model)


def _record_error(msg: str) -> None:
    u = _usage.get()
    if u is not None:
        u["errors"].append(msg[:200])


def active_model() -> str:
    return "mock" if config.MOCK_LLM else f"ollama:{config.OLLAMA_MODEL}"


def _ollama_chat(messages: list[dict]) -> str:
    r = httpx.post(f"{config.OLLAMA_URL}/api/chat", timeout=config.LLM_TIMEOUT, json={
        "model": config.OLLAMA_MODEL, "messages": messages, "format": "json",
        "stream": False, "keep_alive": config.OLLAMA_KEEP_ALIVE, "options": {"temperature": 0, "num_ctx": config.OLLAMA_NUM_CTX},
    })
    r.raise_for_status()
    data = r.json()
    _record(f"ollama:{config.OLLAMA_MODEL}", data.get("prompt_eval_count", 0), data.get("eval_count", 0))
    return data["message"]["content"]


def _cloud_chat(messages: list[dict]) -> str:
    r = httpx.post(f"{config.CLOUD_BASE_URL.rstrip('/')}/chat/completions", timeout=config.LLM_TIMEOUT,
                   headers={"Authorization": f"Bearer {config.CLOUD_API_KEY}"},
                   json={"model": config.CLOUD_MODEL, "messages": messages, "temperature": 0,
                         "response_format": {"type": "json_object"}})
    r.raise_for_status()
    data = r.json()
    usage = data.get("usage", {})
    _record(f"cloud:{config.CLOUD_MODEL}", usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
    return data["choices"][0]["message"]["content"]


def _chat(messages: list[dict]) -> str:
    try:
        return _ollama_chat(messages)
    except (httpx.HTTPError, KeyError) as e:
        _record_error(f"ollama: {e}")
        if config.CLOUD_FALLBACK and config.CLOUD_BASE_URL:
            return _cloud_chat(messages)
        raise LLMError(f"LLM unavailable: {e}") from e


def complete_json(system: str, user: str, schema: Type[T], retries: int = 1) -> T:
    """Call the LLM and return a validated `schema` instance, or raise LLMError."""
    if config.MOCK_LLM:
        raise LLMError("MOCK_LLM enabled")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    last_err = ""
    for attempt in range(retries + 1):
        t0 = time.time()
        raw = _chat(messages)
        try:
            return schema.model_validate(json.loads(raw))
        except (json.JSONDecodeError, ValidationError) as e:
            last_err = str(e)
            _record_error(f"invalid JSON on attempt {attempt + 1} ({time.time() - t0:.1f}s)")
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": "Your output did not match the required JSON schema: "
                          f"{last_err[:400]}. Reply again with valid JSON only."}]
    raise LLMError(f"invalid structured output: {last_err[:200]}")
