"""100% dynamic, provider-agnostic LLM client (no hardcoded models or presets).

Works with any OpenAI-compatible endpoint:
- Local: Ollama, LM Studio, vLLM, llama.cpp server
- Cloud: Groq, Gemini, OpenAI, OpenRouter, DeepSeek, Together, etc.

Supports per-request UI overrides OR .env defaults:
  LLM_BASE_URL   (e.g. http://localhost:11434/v1)
  LLM_API_KEY    (optional for local servers; falls back to GROQ_API_KEY)
  LLM_MODEL      (any model ID served by that endpoint; falls back to GROQ_MODEL)
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple


def resolve_llm_config(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> Tuple[str, str, str]:
    """Return (base_url, api_key, model) using UI overrides first, then .env."""
    url = (
        (base_url or "").strip()
        or os.getenv("LLM_BASE_URL", "").strip()
        or ("https://api.groq.com/openai/v1" if os.getenv("GROQ_API_KEY") else "")
    )
    key = (
        (api_key or "").strip()
        or os.getenv("LLM_API_KEY", "").strip()
        or os.getenv("GROQ_API_KEY", "").strip()
        or ("local" if "localhost" in url or "127.0.0.1" in url else "")
    )
    mdl = (
        (model or "").strip()
        or os.getenv("LLM_MODEL", "").strip()
        or os.getenv("GROQ_MODEL", "").strip()
    )
    return url.rstrip("/"), key, mdl


def is_llm_configured(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> bool:
    url, key, mdl = resolve_llm_config(base_url, api_key, model)
    return bool(url and key and mdl)


def list_available_models(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> List[str]:
    """Dynamically query GET <base_url>/models so retired model IDs never break the app."""
    from openai import OpenAI  # type: ignore

    url, key, _ = resolve_llm_config(base_url, api_key, None)
    if not url:
        raise ValueError("Enter a Base URL first (e.g. http://localhost:11434/v1).")
    if not key:
        raise ValueError("API key is required for this remote endpoint.")

    client = OpenAI(api_key=key, base_url=url, timeout=15.0, max_retries=0)
    resp = client.models.list()
    return sorted({m.id for m in resp.data if getattr(m, "id", None)})


def _extract_json(raw: str) -> Dict[str, Any]:
    """Parse JSON even if a local model wraps output in ```json ... ``` fences."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def chat_json(
    prompt: str,
    max_tokens: int = 4096,
    timeout: float = 60.0,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Send a prompt to any OpenAI-compatible model and return parsed JSON.
    Automatically retries without response_format if the endpoint doesn't support it.
    """
    from openai import OpenAI  # type: ignore

    url, key, mdl = resolve_llm_config(base_url, api_key, model)
    if not url or not mdl:
        raise RuntimeError("Configure LLM_BASE_URL and LLM_MODEL in UI or .env.")
    if not key:
        raise RuntimeError("Configure LLM_API_KEY in UI or .env.")

    client = OpenAI(api_key=key, base_url=url, timeout=timeout, max_retries=1)
    kwargs: Dict[str, Any] = {
        "model": mdl,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    try:
        resp = client.chat.completions.create(
            response_format={"type": "json_object"},
            **kwargs,
        )
    except Exception as exc:
        if "response_format" in str(exc).lower() or "json_object" in str(exc).lower():
            resp = client.chat.completions.create(**kwargs)
        else:
            raise

    content = resp.choices[0].message.content or "{}"
    return _extract_json(content)