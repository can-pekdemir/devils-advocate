"""Thin LLM interface plus robust JSON extraction."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Protocol

from .errors import LLMFormatError

DEFAULT_MODEL = "claude-sonnet-5-5"


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class AnthropicLLM:
    """Calls the Anthropic Messages API. The client is injectable for testing."""

    def __init__(self, model: str | None = None, max_tokens: int = 2000, client: Any = None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self._client = client
        self._model = model or os.environ.get("DEVILS_ADVOCATE_MODEL") or DEFAULT_MODEL
        self._max_tokens = max_tokens

    def complete(self, system: str, user: str) -> str:
        message = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in message.content if getattr(b, "type", None) == "text")


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> Any:
    """Parse JSON from model output, tolerating code fences and surrounding prose."""
    candidates = [text.strip()]
    fenced = _FENCE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    # Last resort: the first object/array that parses, scanning left to right.
    decoder = json.JSONDecoder()
    for source in candidates:
        for i, ch in enumerate(source):
            if ch in "[{":
                try:
                    value, _ = decoder.raw_decode(source, i)
                except json.JSONDecodeError:
                    continue
                return value
    raise LLMFormatError(f"no JSON found in model output: {text[:80]!r}")


def complete_json(llm: LLM, system: str, user: str, retries: int = 1) -> Any:
    """Call the model and parse its reply as JSON, retrying once with a nudge."""
    prompt = user
    error: LLMFormatError | None = None
    for _ in range(retries + 1):
        raw = llm.complete(system, prompt)
        try:
            return extract_json(raw)
        except LLMFormatError as exc:
            error = exc
            prompt = user + "\n\nYour previous reply was not valid JSON. Reply with ONLY the JSON."
    assert error is not None
    raise error
