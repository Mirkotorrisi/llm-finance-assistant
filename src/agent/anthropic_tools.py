"""Agent backend on the Anthropic API (needs ANTHROPIC_API_KEY).

The same agent as the ``claude`` (Claude Code headless) and ``openai`` backends on a third engine: the system
prompt is the plugin's SKILL.md and the tools are ``finance-mcp``'s registry (``anthropic_tools()`` / ``call_tool``),
so a tool added there works everywhere and nothing here maps tool names to REST calls.

One turn is a loop: stream the model's reply (text goes out as ``text_delta`` as it arrives), run the tool calls it
asks for, feed every result back in one user message, until it answers without calling a tool. The conversation is
kept in memory per chat session as plain dicts (the full assistant content, thinking blocks included, is replayed
unchanged: the API needs it). The system prompt and the tool list carry ``cache_control`` so they are read from the
prompt cache after the first request of a session; adaptive thinking is on; a safety refusal is answered politely and
the ``fallbacks: "default"`` option lets the API re-run a declined request on a fallback model.

Unlike the ``claude`` backend this one bills the API key, not the user's Claude subscription: ``child_env`` keeps the
key away from the ``claude`` subprocesses, so switching ``FINANCE_BACKEND`` never moves the other engine onto it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from finance_mcp.registry import WEB_RESEARCH_TOOL, ApiClient, ToolError, anthropic_tools, call_tool
from src.agent.base import (
    AgentBackend,
    Event,
    current_auth_token,
    done,
    error,
    status,
    text_delta,
    ui_component,
)
from src.agent.claude_code import ClaudeConfig, load_system_prompt, normalize_component
from src.agent.confirm import confirm_writes_enabled, pending_actions
from src.agent.openai_tools import (
    MAX_REMEMBERED_SESSIONS,
    MAX_TOOL_RESULT_CHARS,
    _Conversation,
    _trim,
)
from src.research import web_search_enabled

logger = logging.getLogger(__name__)

RENDER_TOOL = "render_component"
DEFAULT_MODEL = "claude-opus-5-5"
# Server-side fallback on a safety refusal: the API re-runs the request on a fallback model it picks by category.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
REFUSAL_TEXT = "Non posso rispondere a questa richiesta."


@dataclass
class AnthropicConfig:
    model: str = field(default_factory=lambda: os.getenv("FINANCE_ANTHROPIC_MODEL", DEFAULT_MODEL))
    # thinking depth / token spend: low | medium | high | xhigh | max (chat does well at medium)
    effort: str = field(default_factory=lambda: os.getenv("FINANCE_ANTHROPIC_EFFORT", "medium"))
    max_tokens: int = field(default_factory=lambda: int(os.getenv("FINANCE_ANTHROPIC_MAX_TOKENS", "16000")))
    api_url: str = field(default_factory=lambda: os.getenv("FINANCE_API_URL", "http://localhost:8080"))
    # destructive tools wait for the user's click in the app (FINANCE_CHAT_CONFIRM_WRITES, default on)
    confirm_writes: bool = field(default_factory=confirm_writes_enabled)
    # the quarantined web search tool (FINANCE_WEB_SEARCH, default on); see src.research
    web_search: bool = field(default_factory=web_search_enabled)
    max_steps: int = field(default_factory=lambda: int(os.getenv("FINANCE_MAX_TOOL_STEPS", "12")))
    turn_timeout: float = field(default_factory=lambda: float(os.getenv("FINANCE_TURN_TIMEOUT", "180")))
    session_ttl: float = field(default_factory=lambda: float(os.getenv("FINANCE_SESSION_TTL", "21600")))
    max_messages: int = field(default_factory=lambda: int(os.getenv("FINANCE_MAX_HISTORY_MESSAGES", "80")))
    skill_path: Path = field(default_factory=lambda: ClaudeConfig().skill_path)
    extra_skill_paths: list[Path] = field(default_factory=lambda: ClaudeConfig().extra_skill_paths)

    def __post_init__(self) -> None:
        self.skill_path = Path(self.skill_path)
        self.extra_skill_paths = [Path(p) for p in self.extra_skill_paths]


def _tool_result(tool_use_id: str, payload: Any, is_error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=str)
    if len(text) > MAX_TOOL_RESULT_CHARS:
        text = text[:MAX_TOOL_RESULT_CHARS] + "… [truncated: ask for a narrower period or filter]"
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tool_use_id, "content": text}
    if is_error:
        block["is_error"] = True
    return block


def _dump(block: Any) -> dict[str, Any]:
    """An SDK content block as the plain dict the API accepts back (thinking signatures included)."""
    if isinstance(block, dict):
        return block
    if hasattr(block, "model_dump"):
        return block.model_dump(exclude_none=True)
    return dict(vars(block))


def _cached_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The registry's tools, the last one marked as a cache breakpoint (the whole list is then cached)."""
    tools = [dict(t) for t in tools]
    if tools:
        tools[-1]["cache_control"] = {"type": "ephemeral"}
    return tools


class AnthropicBackend(AgentBackend):
    name = "anthropic"

    def __init__(self, cfg: AnthropicConfig | None = None, client: Any = None) -> None:
        self.cfg = cfg or AnthropicConfig()
        self._client = client  # injectable for tests; built on first use otherwise
        self._tools = _cached_tools(anthropic_tools(web=self.cfg.web_search))
        self._sessions: dict[str, _Conversation] = {}

    # ------------------------------------------------------------------ plumbing

    def _anthropic(self) -> Any:
        if self._client is None:
            if not os.getenv("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
            from anthropic import AsyncAnthropic

            self._client = AsyncAnthropic()
        return self._client

    def _conversation(self, session_id: str, user_id: str, workspace_id: int | None) -> _Conversation:
        now = time.monotonic()
        for sid, conv in list(self._sessions.items()):
            if now - conv.last_used > self.cfg.session_ttl and not conv.lock.locked():
                self._sessions.pop(sid, None)
        conv = self._sessions.get(session_id)
        if conv is not None and (conv.user_id != user_id or conv.workspace_id != workspace_id):
            conv = None  # another user or project: the tools are bound to them, start afresh
        if conv is None:
            conv = _Conversation(user_id, workspace_id)
            self._sessions[session_id] = conv
            while len(self._sessions) > MAX_REMEMBERED_SESSIONS:
                oldest = min((k for k in self._sessions if k != session_id), key=lambda k: self._sessions[k].last_used, default=None)
                if oldest is None:
                    break
                self._sessions.pop(oldest, None)
        conv.last_used = now
        return conv

    def has_session(self, session_id: str, user_id: str, workspace_id: int | None = None) -> bool:
        conv = self._sessions.get(session_id)
        return conv is not None and conv.user_id == user_id and conv.workspace_id == workspace_id and bool(conv.messages)

    # ------------------------------------------------------------------ one turn

    async def run_turn(
        self, session_id: str, user_id: str, message: str, workspace_id: int | None = None
    ) -> AsyncIterator[Event]:
        conv = self._conversation(session_id, user_id, workspace_id)
        async with conv.lock:
            checkpoint = len(conv.messages)
            conv.messages.append({"role": "user", "content": message})
            api = ApiClient(
                base_url=self.cfg.api_url, default_user_id=user_id, workspace_id=workspace_id,
                auth_token=current_auth_token.get(),
            )
            try:
                async for event in self._loop(conv, api, session_id):
                    yield event
                _trim(conv.messages, self.cfg.max_messages)
            except asyncio.CancelledError:  # the client went away mid-turn
                del conv.messages[checkpoint:]
                raise
            except Exception as e:  # surfaced to the client as an error event
                logger.exception("Anthropic turn failed")
                del conv.messages[checkpoint:]  # never keep tool calls that have no result
                yield error(f"Anthropic backend failed: {e}")
            finally:
                conv.last_used = time.monotonic()
                await api.aclose()

    def _request(self, conv: _Conversation, system_prompt: str) -> dict[str, Any]:
        return {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens,
            "system": [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}],
            "tools": self._tools,
            "messages": conv.messages,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.cfg.effort},
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }

    async def _loop(self, conv: _Conversation, api: ApiClient, session_id: str = "") -> AsyncIterator[Event]:
        client = self._anthropic()
        deadline = time.monotonic() + self.cfg.turn_timeout
        system_prompt = load_system_prompt(self.cfg, conv.user_id)  # type: ignore[arg-type]
        text_parts: list[str] = []
        components: list[dict[str, Any]] = []

        for _ in range(self.cfg.max_steps):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("the turn took too long")
            had_text = bool(text_parts)
            started_text = False
            # the SDK timeout bounds connect/read; the turn deadline is checked between events (an async generator
            # must not be cancelled from inside an asyncio.timeout while suspended at a yield)
            async with client.beta.messages.stream(**self._request(conv, system_prompt), timeout=remaining) as stream:
                async for event in stream:
                    if time.monotonic() > deadline:
                        raise TimeoutError("the turn took too long")
                    if getattr(event, "type", None) != "text":
                        continue
                    if not started_text and had_text:  # new text after tool calls: keep paragraphs apart
                        text_parts.append("\n\n")
                        yield text_delta("\n\n")
                    started_text = True
                    text_parts.append(event.text)
                    yield text_delta(event.text)
                response = await stream.get_final_message()

            content = [_dump(b) for b in response.content]
            conv.messages.append({"role": "assistant", "content": content})
            stop = response.stop_reason
            tool_uses = [b for b in content if b.get("type") == "tool_use"]

            if stop == "refusal":
                # the whole chain (model and fallback) declined: say so, without an error in the chat
                yield text_delta(REFUSAL_TEXT)
                text_parts.append(REFUSAL_TEXT)
                yield done("".join(text_parts), components)
                return
            if stop == "max_tokens":
                raise RuntimeError("the answer was cut off (max_tokens): ask for a narrower question")
            if stop == "pause_turn":  # a server tool paused the turn: send it back to continue
                continue
            if not tool_uses:
                yield done("".join(text_parts), components)
                return

            results: list[dict[str, Any]] = []
            for use in tool_uses:
                name, use_id, args = str(use.get("name")), str(use.get("id")), use.get("input")
                yield status(name)  # render_component too: the chat shows a card is being prepared
                if not isinstance(args, dict):
                    results.append(_tool_result(use_id, "Error: invalid arguments: must be a JSON object", is_error=True))
                    continue
                try:
                    result = await asyncio.wait_for(
                        call_tool(
                            api, name, args, confirm=self.cfg.confirm_writes, web=self.cfg.web_search,
                            confirm_all=conv.web_tainted,
                        ),
                        timeout=max(deadline - time.monotonic(), 1),
                    )
                except ToolError as e:
                    results.append(_tool_result(use_id, f"Error: {e}", is_error=True))
                    continue
                except Exception as e:  # noqa: BLE001 - the model should see a failure and can recover
                    logger.warning("tool %s failed: %s", name, e)
                    results.append(_tool_result(use_id, f"Error: {type(e).__name__}: {e}", is_error=True))
                    continue
                results.append(_tool_result(use_id, result))
                if name == WEB_RESEARCH_TOOL:
                    conv.web_tainted = True
                pending = pending_actions.register(result, session_id, conv.user_id, conv.workspace_id, len(components))
                if pending:  # a deferred destructive tool: the user confirms it in the card
                    components.append(pending)
                    yield ui_component(pending)
                if name == RENDER_TOOL:
                    comp = normalize_component(args, len(components))
                    if comp.get("type"):
                        components.append(comp)
                        yield ui_component(comp)
            # every result of the turn in ONE user message, or the model stops making parallel calls
            conv.messages.append({"role": "user", "content": results})

        raise RuntimeError(f"no final answer after {self.cfg.max_steps} tool steps")

    # ------------------------------------------------------------------ lifecycle

    async def aclose(self) -> None:
        client, self._client = self._client, None
        close = getattr(client, "close", None)
        if close is not None:
            result = close()
            if asyncio.iscoroutine(result):
                await result

    def info(self) -> dict[str, Any]:
        return {"backend": self.name, "model": self.cfg.model, "effort": self.cfg.effort, "sessions": len(self._sessions)}
