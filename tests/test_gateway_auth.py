"""Authentication at the gateway (FINANCE_AUTH_MODE=on): tokens issued by the API, the CSRF rule for the cookie,
service tokens towards the API. In mode off everything behaves as before (the client's user id is trusted)."""

import json
import time
import uuid

import httpx
import jwt
import pytest
from fastapi.testclient import TestClient

from src import auth
from src.agent.base import AgentBackend, done, text_delta
from src.agent.confirm import PendingAction, pending_actions
from src.api_client import request_context, scope_headers
from src.auth import COOKIE_NAME, TokenChecker, background_token, decode, service_token

SECRET = "test-secret-" + "x" * 40


def token(sub="alice", kind="session", ttl=600, secret=SECRET, **extra):
    now = int(time.time())
    return jwt.encode({"sub": sub, "kind": kind, "iat": now, "exp": now + ttl, "jti": uuid.uuid4().hex, **extra}, secret, algorithm="HS256")


class FakeApi:
    """Only ``GET /api/auth/me``: answers from ``users`` (token -> user dict) or 401."""

    def __init__(self):
        self.users: dict[str, dict] = {}
        self.calls = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/auth/me"
        self.calls += 1
        bearer = request.headers.get("authorization", "")[7:]
        user = self.users.get(bearer)
        if user is None:
            return httpx.Response(401, json={"detail": "nope"})
        return httpx.Response(200, json=user)


class Recorder(AgentBackend):
    name = "stub"

    def __init__(self):
        self.users: list[str] = []

    async def run_turn(self, session_id, user_id, message, workspace_id=None):
        self.users.append(user_id)
        yield text_delta("ok")
        yield done("ok", [])


@pytest.fixture
def gateway(monkeypatch):
    api, backend = FakeApi(), Recorder()
    monkeypatch.setattr("src.routes.agent_chat.get_backend", lambda: backend)
    monkeypatch.setenv("FINANCE_AUTH_SECRET", SECRET)
    monkeypatch.setattr(auth, "_checker", TokenChecker("http://api.test", transport=httpx.MockTransport(api.handler)))
    from app import app

    return TestClient(app), api, backend


def events(res):
    return [json.loads(chunk[len("data: "):]) for chunk in res.text.strip().split("\n\n")]


def chat(client, **kw):
    body = {"message": "ciao", "session_id": "s1", "user_id": "claimed", **kw.pop("body", {})}
    return client.post("/chat/stream", json=body, **kw)


# ── mode off: as before ──────────────────────────────────────────────────────────


def test_mode_off_trusts_the_client_user_id(gateway, monkeypatch):
    monkeypatch.setenv("FINANCE_AUTH_MODE", "off")
    client, api, backend = gateway
    assert events(chat(client))[-1]["type"] == "done"
    assert backend.users == ["claimed"]
    assert api.calls == 0
    assert background_token("claimed") is None
    with request_context(3, "claimed"):
        assert "Authorization" not in scope_headers()


# ── mode on ──────────────────────────────────────────────────────────────────────


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("FINANCE_AUTH_MODE", "on")


def test_a_request_without_a_token_is_refused_but_health_is_public(gateway, on, monkeypatch):
    client, _, backend = gateway
    assert chat(client).status_code == 401
    assert client.get("/health").status_code == 200
    assert client.get("/agent/info").status_code == 200  # backend name only: `finance status` reads it without a token
    assert client.get("/banking/callback", follow_redirects=False).status_code == 302  # the bank's redirect back
    # the Amazon email webhook has its own secret instead of a token (the job itself is not run here)
    monkeypatch.setenv("AMAZON_WEBHOOK_SECRET", "hook-secret")

    async def no_job(job_id, thread):
        return None

    monkeypatch.setattr("src.routes.webhooks._process", no_job)
    thread = {"threadId": "t", "messages": [{"messageId": "m", "subject": "x", "plainText": "y"}]}
    assert client.post("/webhooks/amazon-email", json=thread).status_code == 401
    assert client.post("/webhooks/amazon-email", json=thread, headers={"X-Webhook-Secret": "hook-secret"}).status_code == 202
    assert client.get("/webhooks/amazon-email/jobs/nope").status_code == 401  # polling needs a session
    assert backend.users == []


def test_a_bad_or_expired_token_is_refused(gateway, on):
    client, _, _ = gateway
    assert chat(client, headers={"Authorization": "Bearer nonsense"}).status_code == 401
    assert chat(client, headers={"Authorization": f"Bearer {token(secret='another' * 8)}"}).status_code == 401
    assert chat(client, headers={"Authorization": f"Bearer {token(ttl=-10)}"}).status_code == 401
    res = chat(client, headers={"Authorization": f"Bearer {token(kind='weird')}"})
    assert res.status_code == 401


def test_the_token_user_wins_over_the_body_and_is_confirmed_with_the_api_once(gateway, on):
    client, api, backend = gateway
    t = token("alice")
    api.users[t] = {"id": "alice", "email": "a@example.com", "is_admin": False}
    for _ in range(2):
        res = chat(client, headers={"Authorization": f"Bearer {t}"})
        assert events(res)[-1]["type"] == "done"
    assert backend.users == ["alice", "alice"]  # never "claimed"
    assert api.calls == 1  # the second request hit the cache


def test_a_token_the_api_no_longer_accepts_is_refused(gateway, on):
    client, api, backend = gateway
    t = token("alice")  # not in api.users: revoked, disabled or version mismatch
    assert chat(client, headers={"Authorization": f"Bearer {t}"}).status_code == 401
    assert backend.users == []


def test_a_cookie_request_must_come_from_our_own_site(gateway, on):
    client, api, backend = gateway
    t = token("alice")
    api.users[t] = {"id": "alice"}
    client.cookies.set(COOKIE_NAME, t)
    assert chat(client).status_code == 403  # no Sec-Fetch-Site, no Origin: refused
    assert chat(client, headers={"Origin": "https://evil.example"}).status_code == 403
    assert chat(client, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert chat(client, headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200
    assert chat(client, headers={"Origin": "http://localhost:3000"}).status_code == 200
    assert client.get("/agent/info").status_code == 200  # GET needs no CSRF check
    assert backend.users == ["alice", "alice"]


def test_a_service_token_needs_no_api_round_trip(gateway, on):
    client, api, backend = gateway
    res = chat(client, headers={"Authorization": f"Bearer {service_token('bob')}"})
    assert events(res)[-1]["type"] == "done"
    assert backend.users == ["bob"]
    assert api.calls == 0


def test_a_pending_action_can_only_be_confirmed_by_its_owner(gateway, on, monkeypatch):
    client, api, _ = gateway
    executed = []

    async def fake_execute(item, api_url):
        executed.append(item.user_id)
        return {"deleted": True}

    monkeypatch.setattr("src.routes.agent_chat.execute", fake_execute)
    item = PendingAction("c" * 12, "s1", "alice", 3, "delete_transaction", {"transaction_id": 1})
    pending_actions._items[item.confirmation_id] = item
    for who in ("alice", "bob"):
        api.users[token(who)] = {"id": who}
    bob = next(t for t, u in api.users.items() if u["id"] == "bob")
    alice = next(t for t, u in api.users.items() if u["id"] == "alice")
    res = client.post("/chat/confirm", json={"confirmation_id": item.confirmation_id}, headers={"Authorization": f"Bearer {bob}"})
    assert res.status_code == 403
    assert item.confirmation_id in pending_actions._items  # still waiting for alice
    res = client.post("/chat/confirm", json={"confirmation_id": item.confirmation_id}, headers={"Authorization": f"Bearer {alice}"})
    assert res.status_code == 200 and res.json()["status"] == "done"
    assert executed == ["alice"]


def test_the_gateway_signs_service_tokens_for_the_api(on, monkeypatch):
    monkeypatch.setenv("FINANCE_AUTH_SECRET", SECRET)
    with request_context(3, "alice"):
        headers = scope_headers()
        claims = decode(headers["Authorization"][7:])
    assert claims["sub"] == "alice" and claims["kind"] == "service"
    assert headers["X-User-Id"] == "alice" and headers["X-Workspace-Id"] == "3"
    with request_context(None, None):  # scheduled bank sync: no user
        assert decode(scope_headers()["Authorization"][7:])["sub"] == "gateway"
    explicit = token("carol")
    with request_context(None, "carol", token=explicit):
        assert scope_headers()["Authorization"] == f"Bearer {explicit}"
    assert "Authorization" not in scope_headers()  # outside the block


def test_the_chat_history_sends_the_service_token(on, monkeypatch):
    monkeypatch.setenv("FINANCE_AUTH_SECRET", SECRET)
    from src.chat_history import ChatHistoryStore

    headers = ChatHistoryStore._headers("alice", 2)
    assert decode(headers["Authorization"][7:])["sub"] == "alice"
    monkeypatch.setenv("FINANCE_AUTH_MODE", "off")
    assert "Authorization" not in ChatHistoryStore._headers("alice", 2)


def test_production_forces_auth_on_and_a_missing_secret_fails_fast(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("FINANCE_AUTH_MODE", "off")
    assert auth.auth_mode() == "on"
    monkeypatch.delenv("FINANCE_AUTH_SECRET", raising=False)
    monkeypatch.setenv("FINANCE_SECRETS_DIR", "/nonexistent/finance-secrets")
    with pytest.raises(RuntimeError):
        auth.require_secret()


def test_the_development_secret_is_read_from_the_shared_file(monkeypatch, tmp_path):
    monkeypatch.delenv("FINANCE_AUTH_SECRET", raising=False)
    monkeypatch.setenv("FINANCE_SECRETS_DIR", str(tmp_path))
    (tmp_path / "auth-secret").write_text("from-the-api\n")
    assert auth.auth_secret() == "from-the-api"
