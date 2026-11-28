"""Anthropic API provider for the batch jobs (needs ANTHROPIC_API_KEY).

Structured answers use the Messages API's structured outputs (``messages.parse`` with a Pydantic model); the merchant
web search uses the server-side ``web_search`` tool. Unlike ``ClaudeClient`` (headless Claude Code on the user's
subscription) every call here bills the API key.
"""

from __future__ import annotations

import os
from typing import Any

from src.llm.base import LLMClient, LLMError, T

DEFAULT_MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000
WEB_SEARCH_TOOL = {"type": "web_search_20260209", "name": "web_search"}


def default_batch_model() -> str:
    """``FINANCE_ANTHROPIC_BATCH_MODEL``, else the chat model (``FINANCE_ANTHROPIC_MODEL``), else the default."""
    return os.getenv("FINANCE_ANTHROPIC_BATCH_MODEL") or os.getenv("FINANCE_ANTHROPIC_MODEL") or DEFAULT_MODEL


class AnthropicClient(LLMClient):
    name = "anthropic"

    def __init__(self, model: str | None = None, client: Any = None) -> None:
        self.model = model or default_batch_model()
        self._client: Any = client  # injectable for tests; built on first use otherwise

    def _get_client(self) -> Any:
        if self._client is None:
            if not os.getenv("ANTHROPIC_API_KEY"):
                raise LLMError("ANTHROPIC_API_KEY is not set")
            from anthropic import AsyncAnthropic

            self._client = AsyncAnthropic()
        return self._client

    async def structured(self, system: str, user: str, schema: type[T], *, temperature: float = 0.0) -> T:
        # temperature is not a parameter of the current API (the model decides); accepted for interface parity
        client = self._get_client()
        try:
            response = await client.messages.parse(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=schema,
            )
        except Exception as e:
            raise LLMError(f"Anthropic request failed: {e}") from e
        if getattr(response, "stop_reason", None) == "refusal":
            raise LLMError("Anthropic declined the request (refusal)")
        parsed = getattr(response, "parsed_output", None)
        if parsed is None:
            raise LLMError("Anthropic returned no structured output")
        return parsed

    async def web_search(self, prompt: str) -> str:
        client = self._get_client()
        try:
            response = await client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                messages=[{"role": "user", "content": prompt}],
                tools=[WEB_SEARCH_TOOL],
            )
        except Exception as e:
            raise LLMError(f"Anthropic request failed: {e}") from e
        return "".join(getattr(b, "text", "") for b in response.content if getattr(b, "type", None) == "text").strip()
