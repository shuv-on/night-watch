"""LLM transports for the rule compiler.

Two wire formats are supported:

* **OpenAI chat completions** -- ``POST {base_url}/chat/completions`` with
  ``messages`` and an optional ``response_format``.
* **Anthropic/Puku messages** -- ``POST {base_url}/messages`` with a
  top-level ``system`` field and ``content`` blocks in the reply.

Which one is used is decided by ``LLM_API_STYLE``:

* ``openai``  -- the OpenAI chat-completions shape (the default).
* ``puku``    -- the Anthropic-style messages shape.

The Puku endpoint (``https://api-cli.puku.sh/v1/messages``) authenticates with
``Authorization: Bearer <token>`` and returns
``{"content": [{"type": "text", "text": "..."}]}``.

Both transports return the assistant text as a plain string; the caller
parses it as JSON.
"""

from __future__ import annotations

import json
import os

#: Default base URL for the Puku CLI gateway.
PUKU_BASE_URL = "https://api-cli.puku.sh/v1"

#: Default model on the Puku gateway.
PUKU_MODEL = "puku-ai-2.8"


def api_style() -> str:
    """``"puku"`` or ``"openai"``."""
    style = (os.environ.get("LLM_API_STYLE") or "").strip().lower()
    if style in ("puku", "anthropic", "messages"):
        return "puku"
    if style in ("openai", "chat", "chat_completions"):
        return "openai"

    # Infer from the base URL when the style is not set explicitly.
    base = (os.environ.get("LLM_BASE_URL") or "").lower()
    if "puku.sh" in base:
        return "puku"
    return "openai"


def _base_url() -> str:
    if api_style() == "puku":
        return (os.environ.get("LLM_BASE_URL") or PUKU_BASE_URL).rstrip("/")
    return os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1"


def _model() -> str:
    if api_style() == "puku":
        return os.environ.get("LLM_MODEL") or PUKU_MODEL
    return os.environ.get("LLM_MODEL") or "gpt-4o-mini"


def _api_key() -> str:
    return os.environ.get("LLM_API_KEY") or ""


def _max_tokens() -> int:
    raw = os.environ.get("LLM_MAX_TOKENS") or "1200"
    try:
        value = int(raw)
    except ValueError:
        value = 1200
    return max(1, value)


def _timeout() -> float:
    raw = os.environ.get("LLM_TIMEOUT_SECONDS") or "20"
    try:
        value = float(raw)
    except ValueError:
        value = 20.0
    return max(0.5, value)


# --- transports -------------------------------------------------------------


async def _openai_complete(system: str, user: str) -> str:
    """OpenAI chat completions."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        base_url=_base_url(),
        api_key=_api_key(),
        timeout=_timeout(),
        max_retries=0,
    )
    try:
        response = await client.chat.completions.create(
            model=_model(),
            temperature=0,
            max_tokens=_max_tokens(),
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content or "{}"
    finally:
        await client.close()


def _anthropic_text(body: dict) -> str:
    """Pull the assistant text out of an Anthropic-style reply."""
    content = body.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        if parts:
            return "".join(parts)
    # Some gateways answer with a flat {"text": ...} or {"output_text": ...}.
    for key in ("text", "output_text", "completion"):
        value = body.get(key)
        if isinstance(value, str):
            return value
    return "{}"


async def _puku_complete(system: str, user: str) -> str:
    """Anthropic-style messages endpoint (the Puku gateway)."""
    import httpx

    payload = {
        "model": _model(),
        "max_tokens": _max_tokens(),
        "temperature": 0,
        "system": system,
        "messages": [{"role": "user", "content": user}],
    }
    headers = {
        "Authorization": f"Bearer {_api_key()}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    async with httpx.AsyncClient(timeout=_timeout()) as client:
        response = await client.post(f"{_base_url()}/messages", json=payload, headers=headers)
        response.raise_for_status()
        body = response.json()
    return _anthropic_text(body)


# --- entry point ------------------------------------------------------------


async def complete(system: str, user: str) -> str:
    """Send one system/user exchange and return the assistant's text."""
    if api_style() == "puku":
        return await _puku_complete(system, user)
    return await _openai_complete(system, user)


async def complete_json(system: str, user: str) -> dict:
    """Send one exchange and parse the reply as JSON.

    A reply wrapped in a ```json fence is unwrapped first.
    """
    raw = await complete(system, user)
    return parse_json(raw)


def parse_json(raw: str) -> dict:
    """Parse an assistant reply into a dict, tolerating a code fence."""
    text = (raw or "").strip()
    if not text:
        return {}
    if text.startswith("```"):
        # Drop an optional language tag and the closing fence.
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        # Fall back to the first {...} block in the reply.
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("the model did not return JSON")
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("the model did not return a JSON object")
    return parsed
