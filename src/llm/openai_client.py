"""OpenAI provider (needs OPENAI_API_KEY)."""

from __future__ import annotations

import os
from typing import Any

from src.llm.base import LLMClient, LLMError, ResearchResult, ResearchSource, T


class OpenAIClient(LLMClient):
    name = "openai"

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("FINANCE_OPENAI_MODEL", "gpt-4o-mini")
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise LLMError("OPENAI_API_KEY is not set")
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=api_key)
        return self._client

    async def structured(self, system: str, user: str, schema: type[T], *, temperature: float = 0.0) -> T:
        client = self._get_client()
        try:
            completion = await client.beta.chat.completions.parse(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format=schema,
                temperature=temperature,
            )
        except Exception as e:
            raise LLMError(f"OpenAI request failed: {e}") from e
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raise LLMError("OpenAI returned no structured output")
        return parsed

    async def web_search(self, prompt: str) -> str:
        client = self._get_client()
        try:
            response = await client.responses.create(
                model=self.model, tools=[{"type": "web_search_preview"}], input=prompt
            )
        except Exception as e:
            raise LLMError(f"OpenAI request failed: {e}") from e
        return response.output_text

    async def research(self, system: str, question: str, *, max_searches: int, max_tokens: int) -> ResearchResult:
        # the hosted search tool has no call cap: the system prompt asks for few searches, max_output_tokens bounds
        # the answer and the caller's timeout bounds the whole call
        client = self._get_client()
        try:
            response = await client.responses.create(
                model=self.model,
                instructions=system,
                input=question,
                tools=[{"type": "web_search_preview"}],
                max_output_tokens=max_tokens,
            )
        except Exception as e:
            raise LLMError(f"OpenAI request failed: {e}") from e
        sources: list[ResearchSource] = []
        for item in getattr(response, "output", None) or []:
            for part in getattr(item, "content", None) or []:
                for note in getattr(part, "annotations", None) or []:
                    if getattr(note, "type", None) == "url_citation" and getattr(note, "url", None):
                        sources.append(ResearchSource(title=str(getattr(note, "title", "") or ""), url=str(note.url)))
        return ResearchResult(answer=str(getattr(response, "output_text", "") or ""), sources=sources)
