"""The Anthropic backend: a tool-use loop over finance-mcp's registry on the Messages API, driven here by a scripted
fake client. Nothing reaches the real API (conftest empties ANTHROPIC_API_KEY)."""

import asyncio
import copy
from types import SimpleNamespace

import pytest
import src.agent.anthropic_tools as mod
from anthropic.types.beta import BetaMessage
from src.agent import create_backend
from src.agent.anthropic_tools import (
    FALLBACK_BETA,
    REFUSAL_TEXT,
    AnthropicBackend,
    AnthropicConfig,
)
from src.agent.base import current_auth_token

from finance_mcp import anthropic_tools
from finance_mcp.registry import TOOLS, ToolError


def run(coro):
    return asyncio.run(coro)


# ----------------------------------------------------------------------------- a scripted Anthropic client


def message(*blocks, stop_reason="end_turn"):
    """A final message as the SDK returns it (validated by the SDK's own model)."""
    return BetaMessage.model_validate(
        {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": list(blocks), "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
    )


def text_block(text):
    return {"type": "text", "text": text}


def tool_use(name, args, use_id="toolu_1"):
    return {"type": "tool_use", "id": use_id, "name": name, "input": args}


def thinking(text="..."):
    return {"type": "thinking", "thinking": text, "signature": "sig"}


def reply(*blocks, stop_reason=None):
    """One scripted stream: the text blocks are streamed as ``text`` events, the whole thing is the final message."""
    final_stop = stop_reason or ("tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn")
    events = [SimpleNamespace(type="text", text=b["text"], snapshot=b["text"]) for b in blocks if b["type"] == "text"]
    return {"events": events, "final": message(*blocks, stop_reason=final_stop)}


class _FakeStream:
    def __init__(self, script):
        self.script = script

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def __aiter__(self):
        async def gen():
            for event in self.script["events"]:
                yield event

        return gen()

    async def get_final_message(self):
        return self.script["final"]


class FakeAnthropic:
    """Each ``beta.messages.stream`` call plays the next scripted reply (or raises the given exception)."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))
        self.closed = False

    def _stream(self, **kwargs):
        self.requests.append({**kwargs, "messages": copy.deepcopy(kwargs["messages"])})
        script = self.replies.pop(0)
        if isinstance(script, Exception):
            raise script
        return _FakeStream(script)

    async def close(self):
        self.closed = True


@pytest.fixture
def tools(monkeypatch):
    """Replace the registry's executor: record the calls, answer from a dict (or raise what is given)."""
    calls, results = [], {}

    async def fake_call_tool(api, name, args, **kwargs):
        calls.append((name, args, api.default_user_id, api.workspace_id, api.auth_token))
        outcome = results.get(name, {"ok": True})
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(mod, "call_tool", fake_call_tool)
    return SimpleNamespace(calls=calls, results=results)


def backend(client, **cfg):
    return AnthropicBackend(AnthropicConfig(skill_path="/nonexistent/SKILL.md", **cfg), client=client)


async def collect(b, message_text="ciao", session="s1", user="u1", workspace_id=None):
    return [ev async for ev in b.run_turn(session, user, message_text, workspace_id)]


def types(events):
    return [e["type"] for e in events]


# ----------------------------------------------------------------------------- the request


def test_a_plain_answer_streams_text_and_finishes():
    client = FakeAnthropic(reply(thinking(), text_block("Ciao "), text_block("Mirko")))
    events = run(collect(backend(client)))
    assert types(events) == ["text_delta", "text_delta", "done"]
    assert events[-1] == {"type": "done", "text": "Ciao Mirko", "ui": None}


def test_the_request_uses_caching_adaptive_thinking_effort_and_fallbacks():
    client = FakeAnthropic(reply(text_block("ok")))
    run(collect(backend(client, model="claude-opus-5-5", effort="low", max_tokens=4321), user="u7"))
    req = client.requests[0]
    assert req["model"] == "claude-opus-5-5" and req["max_tokens"] == 4321
    assert req["thinking"] == {"type": "adaptive"}
    assert req["output_config"] == {"effort": "low"}
    assert req["betas"] == [FALLBACK_BETA] and req["fallbacks"] == "default"
    # the system prompt is one cached text block naming the user the tools default to
    assert len(req["system"]) == 1 and req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "u7" in req["system"][0]["text"]
    # the tool list is cached as a whole through a breakpoint on its last entry
    assert req["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert all("cache_control" not in t for t in req["tools"][:-1])
    assert req["messages"] == [{"role": "user", "content": "ciao"}]
    assert isinstance(req["timeout"], float) and req["timeout"] > 0


def test_the_tools_are_the_registry_ones_without_strict_or_forced_choice():
    client = FakeAnthropic(reply(text_block("ok")))
    run(collect(backend(client)))
    req = client.requests[0]
    names = [t["name"] for t in req["tools"]]
    assert names == [t.name for t in TOOLS]
    assert {"list_transactions", "spending_report", "get_investments", "render_component"} <= set(names)
    assert all("strict" not in t for t in req["tools"])
    assert "tool_choice" not in req  # forced tool use is a 400 on Claude Opus 5.5
    assert all(set(t) >= {"name", "description", "input_schema"} for t in anthropic_tools())


# ----------------------------------------------------------------------------- the loop


def test_a_tool_call_is_run_and_its_result_goes_back_in_one_user_message(tools):
    tools.results["spending_report"] = {"total": 120.5}
    client = FakeAnthropic(
        reply(text_block("Vediamo."), tool_use("spending_report", {"start_date": "2026-01-01", "end_date": "2026-01-31"}, "toolu_a")),
        reply(text_block("Hai speso 120,50 €")),
    )
    events = run(collect(backend(client), workspace_id=7, user="u9"))

    assert types(events) == ["text_delta", "status", "text_delta", "text_delta", "done"]
    assert events[1] == {"type": "status", "tool": "spending_report"}
    assert events[2]["text"] == "\n\n"  # the paragraph break between the text before and after a tool call
    assert events[-1]["text"] == "Vediamo.\n\nHai speso 120,50 €"
    assert tools.calls == [("spending_report", {"start_date": "2026-01-01", "end_date": "2026-01-31"}, "u9", 7, None)]

    second = client.requests[1]["messages"]
    assistant, results = second[-2], second[-1]
    assert assistant["role"] == "assistant"
    assert [b["type"] for b in assistant["content"]] == ["text", "tool_use"]
    assert assistant["content"][1] == {"type": "tool_use", "id": "toolu_a", "name": "spending_report", "input": {"start_date": "2026-01-01", "end_date": "2026-01-31"}}
    assert results == {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_a", "content": '{"total": 120.5}'}]}


def test_thinking_blocks_are_replayed_unchanged(tools):
    client = FakeAnthropic(reply(thinking("hmm"), tool_use("get_balance", {}, "toolu_t")), reply(text_block("ok")))
    run(collect(backend(client)))
    assistant = client.requests[1]["messages"][-2]["content"]
    assert assistant[0] == {"type": "thinking", "thinking": "hmm", "signature": "sig"}


def test_several_tool_calls_in_one_reply_all_get_a_result_in_one_message(tools):
    tools.results["get_balance"] = {"balance": 1}
    tools.results["list_accounts"] = [{"id": 1}]
    client = FakeAnthropic(
        reply(tool_use("get_balance", {}, "toolu_1"), tool_use("list_accounts", {}, "toolu_2")),
        reply(text_block("fatto")),
    )
    events = run(collect(backend(client)))
    assert types(events) == ["status", "status", "text_delta", "done"]
    results = client.requests[1]["messages"][-1]
    assert results["role"] == "user" and [r["tool_use_id"] for r in results["content"]] == ["toolu_1", "toolu_2"]
    assert [c[0] for c in tools.calls] == ["get_balance", "list_accounts"]


def test_render_component_is_announced_then_becomes_a_ui_event(tools):
    args = {"type": "SpendingPie", "title": "Spese", "action": {"service": "financialSummary", "method": "getSpendingDistribution", "params": {}}}
    client = FakeAnthropic(reply(tool_use("render_component", args)), reply(text_block("Ecco.")))
    events = run(collect(backend(client)))
    assert types(events) == ["status", "ui_component", "text_delta", "done"]  # the status: a card is being written
    assert events[0]["tool"] == "render_component"
    comp = events[1]["component"]
    assert comp["type"] == "SpendingPie" and comp["order"] == 0 and comp["action"]["service"] == "financialSummary"
    assert events[-1]["ui"] == {"text": "", "components": [comp]}


def test_a_failing_tool_is_reported_as_an_error_result_and_the_model_goes_on(tools):
    tools.results["get_balance"] = ToolError("API error 500: boom")
    client = FakeAnthropic(reply(tool_use("get_balance", {}, "toolu_e")), reply(text_block("Non riesco a leggere il saldo.")))
    events = run(collect(backend(client)))
    assert types(events) == ["status", "text_delta", "done"]
    result = client.requests[1]["messages"][-1]["content"][0]
    assert result == {"type": "tool_result", "tool_use_id": "toolu_e", "content": "Error: API error 500: boom", "is_error": True}


def test_an_unexpected_tool_exception_is_also_an_error_result(tools):
    tools.results["get_balance"] = RuntimeError("socket closed")
    client = FakeAnthropic(reply(tool_use("get_balance", {}, "toolu_e")), reply(text_block("ok")))
    run(collect(backend(client)))
    result = client.requests[1]["messages"][-1]["content"][0]
    assert result["is_error"] is True and "RuntimeError: socket closed" in result["content"]


def test_a_long_tool_result_is_cut(tools):
    tools.results["list_transactions"] = [{"description": "x" * 100}] * 1000
    client = FakeAnthropic(reply(tool_use("list_transactions", {}, "toolu_l")), reply(text_block("ok")))
    run(collect(backend(client)))
    content = client.requests[1]["messages"][-1]["content"][0]["content"]
    assert len(content) < mod.MAX_TOOL_RESULT_CHARS + 100 and content.endswith("filter]")


def test_a_deferred_destructive_tool_becomes_a_confirmation_card(tools):
    """finance-mcp answered pending_confirmation: the model gets that result, the UI a ConfirmAction card, and the
    gateway remembers the action with the session's identity."""
    from src.agent.confirm import pending_actions

    tools.results["undo_import"] = {"pending_confirmation": True, "confirmation_id": "an0001ff", "tool": "undo_import", "args": {"batch_id": 3}}
    client = FakeAnthropic(reply(tool_use("undo_import", {"batch_id": 3}, "toolu_u")), reply(text_block("Conferma nella scheda.")))
    events = run(collect(backend(client), user="u9", workspace_id=7))
    cards = [e["component"] for e in events if e["type"] == "ui_component"]
    assert len(cards) == 1 and cards[0]["type"] == "ConfirmAction"
    assert cards[0]["action"]["params"] == {"confirmationId": "an0001ff", "tool": "undo_import", "args": {"batch_id": 3}}
    assert events[-1]["ui"]["components"] == cards
    item = pending_actions.pop("an0001ff")
    assert item and (item.user_id, item.workspace_id, item.tool, item.args) == ("u9", 7, "undo_import", {"batch_id": 3})


def test_a_refusal_is_answered_politely_without_an_error():
    client = FakeAnthropic(reply(stop_reason="refusal"))
    events = run(collect(backend(client)))
    assert types(events) == ["text_delta", "done"]
    assert events[0]["text"] == REFUSAL_TEXT and events[-1]["text"] == REFUSAL_TEXT


def test_a_truncated_answer_is_an_error_event():
    client = FakeAnthropic(reply(text_block("troppo lun"), stop_reason="max_tokens"))
    events = run(collect(backend(client)))
    assert types(events) == ["text_delta", "error"] and "max_tokens" in events[-1]["message"]


def test_a_model_that_never_stops_calling_tools_is_cut_off(tools):
    client = FakeAnthropic(*[reply(tool_use("get_balance", {}, f"toolu_{i}")) for i in range(3)])
    events = run(collect(backend(client, max_steps=3)))
    assert events[-1]["type"] == "error" and "3 tool steps" in events[-1]["message"]


def test_a_client_error_ends_the_turn_and_rolls_the_conversation_back(tools):
    client = FakeAnthropic(reply(tool_use("get_balance", {}, "toolu_1")), RuntimeError("overloaded"))
    b = backend(client)
    events = run(collect(b))
    assert types(events) == ["status", "error"] and "overloaded" in events[-1]["message"]
    assert not b.has_session("s1", "u1")  # nothing of the failed turn is kept, not even the user message
    assert b._sessions["s1"].messages == []


def test_a_missing_api_key_is_an_error_event(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    events = run(collect(backend(None)))
    assert types(events) == ["error"] and "ANTHROPIC_API_KEY" in events[-1]["message"]


# ----------------------------------------------------------------------------- sessions


def test_the_conversation_is_kept_between_turns():
    client = FakeAnthropic(reply(text_block("uno")), reply(text_block("due")))
    b = backend(client)
    run(collect(b, "primo"))
    assert b.has_session("s1", "u1") and not b.has_session("s1", "u2")
    run(collect(b, "secondo"))
    roles = [m["role"] for m in client.requests[1]["messages"]]
    assert roles == ["user", "assistant", "user"]
    assert client.requests[1]["messages"][-1]["content"] == "secondo"


def test_another_user_or_project_on_the_same_session_starts_afresh():
    client = FakeAnthropic(reply(text_block("a")), reply(text_block("b")), reply(text_block("c")))
    b = backend(client)
    run(collect(b, user="u1"))
    run(collect(b, user="u2"))  # the tools would act for the wrong person: fresh conversation
    assert len(client.requests[1]["messages"]) == 1 and not b.has_session("s1", "u1")
    run(collect(b, user="u2", workspace_id=3))
    assert len(client.requests[2]["messages"]) == 1


def test_old_exchanges_are_dropped_at_a_user_message():
    client = FakeAnthropic(*[reply(text_block(str(i))) for i in range(4)])
    b = backend(client, max_messages=4)
    for i in range(4):
        run(collect(b, f"m{i}"))
    kept = b._sessions["s1"].messages
    assert len(kept) <= 4 and kept[0]["role"] == "user"


def test_the_auth_token_of_the_turn_reaches_the_tools(tools):
    client = FakeAnthropic(reply(tool_use("get_balance", {}, "toolu_1")), reply(text_block("ok")))

    async def scenario():
        token = current_auth_token.set("jwt-abc")
        try:
            return await collect(backend(client))
        finally:
            current_auth_token.reset(token)

    run(scenario())
    assert tools.calls[0][4] == "jwt-abc"


def test_the_client_is_closed_with_the_backend():
    client = FakeAnthropic()
    b = backend(client)
    run(b.aclose())
    assert client.closed and b._client is None


def test_the_factory_builds_it_and_info_describes_it(monkeypatch):
    monkeypatch.setenv("FINANCE_ANTHROPIC_MODEL", "claude-opus-5-5")
    monkeypatch.setenv("FINANCE_ANTHROPIC_EFFORT", "high")
    b = create_backend("anthropic")
    assert isinstance(b, AnthropicBackend)
    assert b.info() == {"backend": "anthropic", "model": "claude-opus-5-5", "effort": "high", "sessions": 0}
    monkeypatch.setenv("FINANCE_BACKEND", "anthropic")
    assert create_backend().name == "anthropic"


def test_defaults():
    cfg = AnthropicConfig()
    assert cfg.model == "claude-opus-5-5" and cfg.effort == "medium" and cfg.max_tokens == 16000


# ----------------------------------------------------------------------------- web research taint


def test_after_web_research_every_write_is_asked_as_a_confirmation(monkeypatch):
    """The backend tells finance-mcp the session is tainted once web_research answered: from then on call_tool gets
    confirm_all=True (every write becomes a card), for the rest of the conversation."""
    seen = []

    async def fake_call_tool(api, name, args, **kwargs):
        seen.append((name, kwargs.get("confirm_all"), kwargs.get("web")))
        return {"answer": "x", "sources": []} if name == "web_research" else {"ok": True}

    monkeypatch.setattr(mod, "call_tool", fake_call_tool)
    client = FakeAnthropic(
        reply(tool_use("add_transaction", {"amount": -1, "category": "c", "description": "d"}, "t1")),
        reply(tool_use("web_research", {"question": "spesa media famiglie"}, "t2")),
        reply(tool_use("add_transaction", {"amount": -2, "category": "c", "description": "d"}, "t3")),
        reply(text_block("fatto")),
        reply(tool_use("list_accounts", {}, "t4")),  # next turn: still tainted
        reply(text_block("ok")),
    )
    b = backend(client)
    run(collect(b))
    run(collect(b, "e ora?"))
    assert seen == [
        ("add_transaction", False, True),
        ("web_research", False, True),
        ("add_transaction", True, True),
        ("list_accounts", True, True),
    ]


def test_web_search_off_hides_the_tool_and_tells_finance_mcp(monkeypatch):
    seen = []

    async def fake_call_tool(api, name, args, **kwargs):
        seen.append(kwargs.get("web"))
        return {"ok": True}

    monkeypatch.setattr(mod, "call_tool", fake_call_tool)
    client = FakeAnthropic(reply(tool_use("list_accounts", {}, "t1")), reply(text_block("ok")))
    run(collect(backend(client, web_search=False)))
    assert "web_research" not in [t["name"] for t in client.requests[0]["tools"]] and seen == [False]
    client = FakeAnthropic(reply(text_block("ok")))
    run(collect(backend(client, web_search=True)))
    assert "web_research" in [t["name"] for t in client.requests[0]["tools"]]
