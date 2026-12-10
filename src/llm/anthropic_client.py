"""Anthropic API provider for the batch jobs (needs ANTHROPIC_API_KEY).

Structured answers use the Messages API's structured outputs (``messages.parse`` with a Pydantic model); the merchant
web search and the chat's quarantined research use the server-side ``web_search`` tool. Unlike ``ClaudeClient``
(headless Claude Code on the user's subscription) every call here bills the API key.
"""

from __future__ import annotations

import os
from typing import Any

from src.llm.base import LLMClient, LLMError, ResearchResult, ResearchSource, T

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_RESEARCH_MODEL = "claude-haiku-5-5"  # the research call summarises search results: a small model is enough
MAX_TOKENS = 16000
WEB_SEARCH_TOOL = {"type": "web_search_20260209", "name": "web_search"}


def default_batch_model() -> str:
    """``FINANCE_ANTHROPIC_BATCH_MODEL``, else the chat model (``FINANCE_ANTHROPIC_MODEL``), else the default."""
    return os.getenv("FINANCE_ANTHROPIC_BATCH_MODEL") or os.getenv("FINANCE_ANTHROPIC_MODEL") or DEFAULT_MODEL


def research_model() -> str:
    """``FINANCE_WEB_SEARCH_MODEL``, else a small model: the research call only reads search results."""
    return os.getenv("FINANCE_WEB_SEARCH_MODEL") or DEFAULT_RESEARCH_MODEL


def _get(block: Any, key: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def _collect(content: list[Any]) -> ResearchResult:
    """The text blocks joined, with the pages they cite (fallback: the pages the searches returned)."""
    text_parts: list[str] = []
    cited: list[ResearchSource] = []
    found: list[ResearchSource] = []
    for block in content or []:
        kind = _get(block, "type")
        if kind == "text":
            text_parts.append(str(_get(block, "text", "") or ""))
            for cite in _get(block, "citations", None) or []:
                url = _get(cite, "url")
                if url:
                    cited.append(ResearchSource(title=str(_get(cite, "title", "") or ""), url=str(url)))
        elif kind == "web_search_tool_result":
            results = _get(block, "content", None)
            for item in results if isinstance(results, list) else []:
                url = _get(item, "url")
                if url:
                    found.append(ResearchSource(title=str(_get(item, "title", "") or ""), url=str(url)))
    return ResearchResult(answer="".join(text_parts).strip(), sources=cited or found)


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

    async def research(
        self, system: str, question: str, *, max_searches: int, max_tokens: int, allowed_domains: list[str] | None = None
    ) -> ResearchResult:
        client = self._get_client()
        tool: dict[str, Any] = {**WEB_SEARCH_TOOL, "max_uses": max_searches, "user_location": {"type": "approximate", "country": "IT"}}
        if allowed_domains:
            tool["allowed_domains"] = list(allowed_domains)
        try:
            response = await client.messages.create(
                model=research_model(),
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": question}],
                tools=[tool],
            )
        except Exception as e:
            raise LLMError(f"Anthropic request failed: {e}") from e
        if getattr(response, "stop_reason", None) == "refusal":
            raise LLMError("Anthropic declined the request (refusal)")
        return _collect(list(response.content or []))
