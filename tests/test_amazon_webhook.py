"""The Amazon email webhook: secret check, one model reading per unseen message, orders posted to the API.

The finance API and the LLM are in-memory fakes; the route is public to the JWT middleware and guarded by its own
shared secret.
"""

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app import app
from src.llm import LLMClient, LLMError
from src.llm.amazon_email import (
    email_text,
    find_order_number,
    read_amazon_email,
    strip_html,
)
from src.routes import webhooks

SECRET = "s3cret-webhook"
BLUEPRINT = {
    "name": "Io",
    "categories": [
        {"key": "shopping", "label": "Shopping"},
        {"key": "bambini", "label": "Bambini", "examples": ["pannolini"]},
        {"key": "casa", "label": "Casa"},
        {"key": "stipendio", "label": "Stipendio", "kind": "income"},
    ],
}

ORDER_HTML = """<html><head><style>.x{}</style></head><body>
<p>Grazie per il tuo ordine, Mirko!</p>
<p>Numero ordine: <b>403-1234567-7654321</b></p>
<table><tr><td>Pannolini Pampers Baby Dry taglia 4</td><td>Quantit&agrave;: 2</td><td>EUR 19,95</td></tr>
<tr><td>Lampadina LED E27</td><td>EUR 15,00</td></tr></table>
<p>Totale ordine: EUR 54,90</p></body></html>"""


def thread(*messages, thread_id="t1"):
    return {
        "threadId": thread_id,
        "subject": messages[0]["subject"],
        "lastMessageDate": messages[-1]["date"],
        "messageCount": len(messages),
        "messages": list(messages),
    }


def order_message(message_id="m1", **over):
    base = {
        "messageId": message_id,
        "date": "2026-11-20T10:15:00+01:00",
        "from": "ordine-aggiornamento@amazon.it",
        "to": "me@example.com",
        "subject": "Il tuo ordine Amazon.it n. 403-1234567-7654321",
        "plainText": "",
        "htmlBody": ORDER_HTML,
    }
    base.update(over)
    return base


def shipping_message(message_id="m2"):
    return {
        "messageId": message_id,
        "date": "2026-11-21T08:00:00+01:00",
        "from": "spedizione-aggiornamento@amazon.it",
        "to": "me@example.com",
        "subject": "Spedito: il tuo ordine 403-1234567-7654321",
        "plainText": "Il tuo pacco è in viaggio. Ordine 403-1234567-7654321. Traccia la spedizione.",
        "htmlBody": "",
    }


class FakeApi:
    def __init__(self):
        self.orders: list[dict] = []
        self.seen: set[str] = set()
        self.workspaces = [{"id": 7, "name": "Personale"}, {"id": 9, "name": "Famiglia"}]
        self.blueprint = BLUEPRINT

    async def request(self, method, path, json=None, params=None):
        if (method, path) == ("GET", "/api/workspaces"):
            return self.workspaces
        if (method, path) == ("GET", "/api/workspaces/current/blueprint"):
            return {"blueprint": self.blueprint}
        if (method, path) == ("GET", "/api/amazon-orders/seen"):
            ids = params["message_ids"].split(",")
            numbers = [n for n in params.get("order_numbers", "").split(",") if n]
            known = {o["order_number"] for o in self.orders if o["email_kind"] == "order_confirmation"}
            return {"seen": sorted(i for i in ids if i in self.seen), "orders": sorted(n for n in numbers if n in known)}
        if (method, path) == ("POST", "/api/amazon-orders"):
            self.seen.add(json["message_id"])
            is_order = json["email_kind"] == "order_confirmation"
            stored = {
                **json, "id": len(self.orders) + 1, "duplicate": False,
                "status": ("matched" if json.get("total") == 54.9 else "unmatched") if is_order else "ignored",
                "transaction_id": 42 if json.get("total") == 54.9 else None,
            }
            self.orders.append(stored)
            return stored
        raise AssertionError(f"unexpected request {method} {path}")


class StubLLM(LLMClient):
    name = "stub"

    def __init__(self, fail=False, wrong_number=False):
        self.fail, self.wrong_number, self.calls = fail, wrong_number, []

    async def structured(self, system, user, schema: type[BaseModel], *, temperature=0.0):
        self.calls.append((system, user, schema))
        if self.fail:
            raise LLMError("provider down")
        if "Spedito" in user:
            return schema.model_validate({"email_kind": "shipping", "order_number": "403-1234567-7654321", "items": [], "summary": "Pacco in viaggio.", "confidence": 0.9})
        return schema.model_validate({
            "email_kind": "order_confirmation",
            "order_number": "999-0000000-0000000" if self.wrong_number else "403-1234567-7654321",
            "order_date": "2026-11-20", "total": 54.9, "currency": "EUR",
            "items": [
                {"name": "Pannolini Pampers Baby Dry taglia 4", "quantity": 2, "unit_price": 19.95, "line_total": 39.9, "category": "bambini", "confidence": 0.95},
                {"name": "Lampadina LED E27", "quantity": 1, "unit_price": 15.0, "line_total": 15.0, "category": "casa", "confidence": 0.8},
            ],
            "summary": "Pannolini e una lampadina.", "confidence": 0.9,
        })

    async def web_search(self, prompt):
        return ""


@pytest.fixture
def env(monkeypatch):
    api, llm = FakeApi(), StubLLM()

    async def fake_get_api_client():
        return api

    monkeypatch.setenv("AMAZON_WEBHOOK_SECRET", SECRET)
    monkeypatch.delenv("AMAZON_WEBHOOK_WORKSPACE_ID", raising=False)
    monkeypatch.setattr("src.routes.webhooks.get_api_client", fake_get_api_client)
    monkeypatch.setattr("src.routes.webhooks.get_llm_client", lambda: llm)
    webhooks._jobs.clear()
    return TestClient(app), api, llm


def post(client, payload, secret=SECRET):
    headers = {"X-Webhook-Secret": secret} if secret is not None else {}
    return client.post("/webhooks/amazon-email", json=payload, headers=headers)


def job(client, res):
    assert res.status_code == 202, res.text
    return client.get(f"/webhooks/amazon-email/jobs/{res.json()['job_id']}").json()


# ── pure helpers ─────────────────────────────────────────────────────────────

def test_html_is_read_as_text_and_the_order_number_is_found():
    text = strip_html(ORDER_HTML)
    assert "Grazie per il tuo ordine" in text and "Quantità: 2" in text and "<" not in text and ".x{}" not in text
    assert email_text("", ORDER_HTML).startswith("Grazie")
    assert email_text("Testo in chiaro abbastanza lungo da bastare per il prompt", ORDER_HTML).startswith("Testo in chiaro")
    assert find_order_number("Il tuo ordine n. 403-1234567-7654321", None) == "403-1234567-7654321"
    assert find_order_number("niente", "neanche qui") is None


async def test_the_reading_is_constrained_to_the_blueprint_and_the_regex_order_number_wins():
    llm = StubLLM(wrong_number=True)
    reading = await read_amazon_email(llm, "Il tuo ordine Amazon.it n. 403-1234567-7654321", "amazon", "2026-11-20", strip_html(ORDER_HTML), BLUEPRINT)
    assert reading.order_number == "403-1234567-7654321"
    assert [i.category for i in reading.items] == ["bambini", "casa"]
    system, user, schema = llm.calls[0]
    assert "exactly one listed category" in system and "- bambini: Bambini (e.g. pannolini)" in user and "stipendio" not in user
    assert "unknown" in str(schema.model_json_schema())  # the enum includes the escape hatch

    free = StubLLM()
    await read_amazon_email(free, "x", "amazon", "", "testo", {})
    assert "short lowercase label" in free.calls[0][0]


# ── the route ────────────────────────────────────────────────────────────────

def test_the_secret_is_required_and_checked(env, monkeypatch):
    client, api, _ = env
    assert post(client, thread(order_message()), secret=None).status_code == 401
    assert post(client, thread(order_message()), secret="wrong").status_code == 401
    assert post(client, {"not": "a thread"}, secret=None).status_code == 401  # the secret is checked before the body
    monkeypatch.setenv("AMAZON_WEBHOOK_SECRET", "")
    assert post(client, thread(order_message())).status_code == 503
    assert api.orders == []


def test_an_order_email_is_read_stored_and_matched_and_a_shipping_notice_is_ignored(env):
    client, api, llm = env
    notice = {**shipping_message(), "subject": "Il tuo pacco è in viaggio", "plainText": "Spedito. Traccia la spedizione."}  # no order number
    result = job(client, post(client, thread(order_message(), notice)))
    assert result["status"] == "complete", result
    assert result["result"]["orders_stored"] == 1 and result["result"]["orders_matched"] == 1 and result["result"]["ignored"] == 1
    assert [r["outcome"] for r in result["result"]["messages"]] == ["stored", "ignored"]

    order, notice = api.orders
    assert order["order_number"] == "403-1234567-7654321" and order["total"] == 54.9 and order["email_kind"] == "order_confirmation"
    assert order["order_date"] == "2026-11-20" and order["received_at"] == "2026-11-20T10:15:00+01:00"
    assert [i["category"] for i in order["items"]] == ["bambini", "casa"] and order["items"][0]["quantity"] == 2
    assert order["thread_id"] == "t1" and order["message_id"] == "m1" and "Pannolini" in order["text"]
    assert notice["email_kind"] == "shipping" and notice["items"] == [] and notice["order_number"] is None
    assert len(llm.calls) == 2


def test_a_follow_up_of_a_known_order_is_kept_without_the_model(env):
    client, api, llm = env
    # the confirmation and its shipping notice in one thread: one reading, the notice is a follow-up
    result = job(client, post(client, thread(order_message(), shipping_message())))
    assert [r["outcome"] for r in result["result"]["messages"]] == ["stored", "follow_up"]
    assert result["result"]["follow_ups"] == 1 and len(llm.calls) == 1
    notice = api.orders[1]
    assert notice["email_kind"] == "follow_up" and notice["order_number"] is None and "403-1234567-7654321" in notice["summary"]
    assert "Il tuo pacco" in notice["text"]  # kept for the user, like every email
    # a later thread about the same order (delivery) never reaches the model either
    delivered = {**shipping_message("m7"), "subject": "Consegnato: il tuo ordine 403-1234567-7654321"}
    result = job(client, post(client, thread(delivered, thread_id="t3")))
    assert result["result"]["messages"][0]["outcome"] == "follow_up" and len(llm.calls) == 1
    # an order number the app does not know is read as before
    unknown = {**shipping_message("m8"), "subject": "Spedito: il tuo ordine", "plainText": "Spedito: ordine 111-2222222-3333333 in viaggio."}
    job(client, post(client, thread(unknown, thread_id="t4")))
    assert len(llm.calls) == 2


def test_a_message_already_stored_is_not_read_again(env):
    client, api, llm = env
    api.seen.add("m1")
    result = job(client, post(client, thread(order_message(), order_message("m3"))))
    assert [r["outcome"] for r in result["result"]["messages"]] == ["already_seen", "stored"]
    assert result["result"]["already_seen"] == 1 and len(llm.calls) == 1 and len(api.orders) == 1


def test_with_the_model_down_the_email_is_kept_unread(env):
    client, api, llm = env
    llm.fail = True
    result = job(client, post(client, thread(order_message())))
    message = result["result"]["messages"][0]
    assert message["outcome"] == "ignored" and "provider down" in message["analysis_error"]
    assert api.orders[0]["email_kind"] == "other" and api.orders[0]["order_number"] is None and "Pannolini" in api.orders[0]["text"]


def test_the_target_workspace_comes_from_the_env_or_the_first_project(env, monkeypatch):
    client, api, _ = env
    seen = []
    original = api.request

    async def spy(method, path, json=None, params=None):
        from src.api_client import scope_headers

        seen.append(scope_headers().get("X-Workspace-Id"))
        return await original(method, path, json=json, params=params)

    api.request = spy
    job(client, post(client, thread(order_message())))
    assert seen[0] is None and set(seen[1:]) == {"7"}  # listed without a scope, then the first project
    monkeypatch.setenv("AMAZON_WEBHOOK_WORKSPACE_ID", "9")
    seen.clear()
    job(client, post(client, thread(order_message("m5"), thread_id="t2")))
    assert set(seen) == {"9"}


def test_a_malformed_payload_is_refused(env):
    client, _, _ = env
    assert post(client, {"threadId": "t", "messages": []}).status_code == 422
    assert post(client, {"messages": [order_message()]}).status_code == 422
