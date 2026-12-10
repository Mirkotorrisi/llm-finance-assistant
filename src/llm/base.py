"""Provider-agnostic LLM interface for the batch jobs (statement parsing, categorization, search).

Interactive chat goes through ``src.agent``; this is for one-shot, non-conversational calls.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """An LLM call failed or the provider is not usable (e.g. missing API key)."""


class ResearchSource(BaseModel):
    """A web page an answer rests on."""

    title: str = ""
    url: str


class ResearchResult(BaseModel):
    """What one isolated web-search call produced: the raw text and the pages it cited (nothing cleaned yet)."""

    answer: str = ""
    sources: list[ResearchSource] = Field(default_factory=list)


class LLMClient(ABC):
    name: str = "abstract"

    @abstractmethod
    async def structured(self, system: str, user: str, schema: type[T], *, temperature: float = 0.0) -> T:
        """Return the model's answer validated against ``schema``."""

    @abstractmethod
    async def web_search(self, prompt: str) -> str:
        """Answer ``prompt`` using web search and return plain text."""

    async def research(self, system: str, question: str, *, max_searches: int, max_tokens: int) -> ResearchResult:
        """Answer ``question`` with the provider's hosted web search in one isolated call: no other tool, no
        conversation, no knowledge of the user. ``max_searches`` caps the searches where the provider allows it,
        ``max_tokens`` the answer. The caller (``src.research``) cleans, caps and filters what comes back.
        Not abstract: a provider (or a test stub) without web search simply cannot research."""
        raise LLMError(f"Web research is not supported by the {self.name} provider")
