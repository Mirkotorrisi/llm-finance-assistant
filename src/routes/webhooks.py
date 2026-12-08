"""Webhooks: machines that push data into the app without a user session.

``POST /webhooks/amazon-email`` receives an email thread forwarded by a Google Apps Script (the user's own Gmail,
filtered on Amazon's order emails). It is outside the JWT middleware (``PUBLIC_PATHS``) and guarded by its own
shared secret in ``X-Webhook-Secret`` (env ``AMAZON_WEBHOOK_SECRET``, compared in constant time). The request is
answered at once with ``202`` and a job id; the work (one model call per unseen message, then ``POST
/api/amazon-orders``, which matches the order to the movement that paid it) runs in the background with the
gateway's service token, in the project ``AMAZON_WEBHOOK_WORKSPACE_ID`` names (else the first one the API lists).
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
from datetime import datetime
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field
from src.api_client import get_api_client, request_context
from src.llm import LLMError, get_llm_client
from src.llm.amazon_email import (
    AmazonEmailReading,
    email_text,
    find_order_number,
    read_amazon_email,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/webhooks", tags=["webhooks"])

SECRET_ENV = "AMAZON_WEBHOOK_SECRET"
WORKSPACE_ENV = "AMAZON_WEBHOOK_WORKSPACE_ID"
MAX_MESSAGES = 50
MAX_BODY_CHARS = 400_000
MAX_JOBS = 200
_jobs: dict[str, dict[str, Any]] = {}
_lock = asyncio.Lock()  # one thread at a time: the same order in two messages must not race the API's upsert


class EmailMessage(BaseModel):
    messageId: str = Field(min_length=1, max_length=128)
    date: str | None = Field(default=None, max_length=64)
    sender: str | None = Field(default=None, alias="from", max_length=300)
    to: str | None = Field(default=None, max_length=300)
    subject: str | None = Field(default=None, max_length=500)
    plainText: str | None = Field(default=None, max_length=MAX_BODY_CHARS)
    htmlBody: str | None = Field(default=None, max_length=MAX_BODY_CHARS * 4)

    model_config = {"populate_by_name": True}


class EmailThread(BaseModel):
    threadId: str = Field(min_length=1, max_length=128)
    subject: str | None = Field(default=None, max_length=500)
    lastMessageDate: str | None = Field(default=None, max_length=64)
    messageCount: int | None = Field(default=None, ge=0)
    messages: list[EmailMessage] = Field(min_length=1, max_length=MAX_MESSAGES)


def configured_secret() -> str:
    return os.getenv(SECRET_ENV, "").strip()


def check_secret(given: str | None) -> None:
    """401 when the header is missing or wrong, 503 when the server has no secret (nothing could be accepted)."""
    expected = configured_secret()
    if not expected:
        raise HTTPException(status_code=503, detail=f"Webhook not configured: set {SECRET_ENV}")
    if not given or not hmac.compare_digest(given.strip().encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid webhook secret")


def require_secret(x_webhook_secret: str | None = Header(default=None)) -> None:
    """As a dependency the check runs before the body is validated: a caller without the secret gets 401, not 422."""
    check_secret(x_webhook_secret)


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


async def target_workspace_id() -> int | None:
    """The project the orders go to: ``AMAZON_WEBHOOK_WORKSPACE_ID``, else the first workspace the API lists for
    the gateway's service token (every project in auth mode on, the unowned ones in mode off)."""
    raw = os.getenv(WORKSPACE_ENV, "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            logger.warning("%s is not an integer: %r", WORKSPACE_ENV, raw)
    api = await get_api_client()
    try:
        with request_context(None, None):  # the gateway's own service token (auth mode on), no scope
            workspaces = await api.request("GET", "/api/workspaces")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not list the workspaces for the Amazon webhook: %s", exc)
        return None
    return workspaces[0]["id"] if workspaces else None


@router.post("/amazon-email", status_code=202, summary="An Amazon email thread forwarded by the user's Gmail script")
async def amazon_email(
    thread: EmailThread,
    background_tasks: BackgroundTasks,
    request: Request,
    _: None = Depends(require_secret),
) -> dict[str, Any]:
    job_id = str(uuid4())
    if len(_jobs) >= MAX_JOBS:  # the script never polls: keep the recent ones only
        for old in list(_jobs)[: len(_jobs) - MAX_JOBS + 1]:
            _jobs.pop(old, None)
    _jobs[job_id] = {"status": "processing", "thread_id": thread.threadId, "messages": len(thread.messages), "step": "queued"}
    background_tasks.add_task(_process, job_id, thread)
    return {"job_id": job_id, "accepted": len(thread.messages)}


@router.get("/amazon-email/jobs/{job_id}", summary="Poll a webhook job (authenticated)")
async def get_job(job_id: str) -> dict[str, Any]:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


async def _process(job_id: str, thread: EmailThread) -> None:
    async with _lock:
        try:
            workspace_id = await target_workspace_id()
            with request_context(workspace_id, None):
                await _run(job_id, thread)
        except Exception as exc:
            logger.error("Amazon webhook job %s failed: %s", job_id, exc, exc_info=True)
            _jobs[job_id] = {**_jobs.get(job_id, {}), "status": "error", "error": str(exc)}


async def _run(job_id: str, thread: EmailThread) -> None:
    api = await get_api_client()
    ids = [m.messageId for m in thread.messages]
    numbers = {n for m in thread.messages if (n := find_order_number(m.subject or "", email_text(m.plainText, m.htmlBody)))}
    try:
        check = await api.request(
            "GET", "/api/amazon-orders/seen", params={"message_ids": ",".join(ids), "order_numbers": ",".join(sorted(numbers))}
        )
        seen, known = set(check["seen"]), set(check.get("orders") or [])
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not check the seen messages: %s", exc)
        seen, known = set(), set()
    try:
        blueprint = (await api.request("GET", "/api/workspaces/current/blueprint")).get("blueprint") or {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read the blueprint for the Amazon webhook: %s", exc)
        blueprint = {}

    results: list[dict[str, Any]] = []
    messages = sorted(thread.messages, key=lambda m: _parse_date(m.date) or datetime.min)
    for index, message in enumerate(messages):
        _jobs[job_id]["step"] = f"reading {index + 1}/{len(messages)}"
        if message.messageId in seen:
            results.append({"message_id": message.messageId, "outcome": "already_seen"})
            continue
        text = email_text(message.plainText, message.htmlBody)
        if not text:
            results.append({"message_id": message.messageId, "outcome": "empty"})
            continue
        subject = message.subject or thread.subject or ""
        reading: AmazonEmailReading | None = None
        error: str | None = None
        number = find_order_number(subject, text)
        if number and number in known:  # shipping, delivery, review request of an order already stored: no model
            payload = _follow_up_payload(thread, message, subject, text, number)
        else:
            try:
                reading = await read_amazon_email(get_llm_client(), subject, message.sender or "", message.date or "", text, blueprint)
            except LLMError as exc:
                error = str(exc)
                logger.warning("Amazon email %s not read: %s", message.messageId, exc)
            payload = _order_payload(thread, message, subject, text, reading)
            if payload["email_kind"] == "order_confirmation":
                known.add(payload["order_number"])  # the next message of the thread about it is a follow-up
        try:
            stored = await api.request("POST", "/api/amazon-orders", json=payload)
        except Exception as exc:  # noqa: BLE001
            results.append({"message_id": message.messageId, "outcome": "error", "error": str(exc)})
            continue
        outcome = "duplicate" if stored.get("duplicate") else "stored"
        if payload["email_kind"] == "follow_up":
            outcome = "follow_up"
        elif payload["email_kind"] != "order_confirmation":
            outcome = "ignored"
        results.append({
            "message_id": message.messageId,
            "outcome": outcome,
            "order_id": stored.get("id"),
            "order_number": stored.get("order_number"),
            "status": stored.get("status"),
            "transaction_id": stored.get("transaction_id"),
            "items": len(stored.get("items") or []),
            **({"analysis_error": error} if error else {}),
        })
    _jobs[job_id] = {
        "status": "complete",
        "thread_id": thread.threadId,
        "messages": len(messages),
        "result": {
            "orders_stored": sum(1 for r in results if r.get("outcome") == "stored"),
            "orders_matched": sum(1 for r in results if r.get("status") == "matched" and r.get("outcome") == "stored"),
            "ignored": sum(1 for r in results if r.get("outcome") == "ignored"),
            "follow_ups": sum(1 for r in results if r.get("outcome") == "follow_up"),
            "already_seen": sum(1 for r in results if r.get("outcome") == "already_seen"),
            "messages": results,
        },
    }
    logger.info("Amazon webhook thread %s: %s", thread.threadId, {k: v for k, v in _jobs[job_id]["result"].items() if k != "messages"})


def _message_base(thread: EmailThread, message: EmailMessage, subject: str, text: str) -> dict[str, Any]:
    received = _parse_date(message.date) or _parse_date(thread.lastMessageDate)
    return {
        "thread_id": thread.threadId,
        "message_id": message.messageId,
        "subject": subject[:300],
        "sender": (message.sender or "")[:200] or None,
        "received_at": received.isoformat() if received else None,
        "text": text,
    }


def _follow_up_payload(thread: EmailThread, message: EmailMessage, subject: str, text: str, number: str) -> dict[str, Any]:
    """An email about an order already stored as a confirmation, kept without reading it (no model call)."""
    return {
        **_message_base(thread, message, subject, text),
        "email_kind": "follow_up",
        "order_number": None,
        "summary": f"Seguito dell'ordine {number}, già registrato: non letto dal modello.",
        "confidence": 1.0,
        "items": [],
    }


def _order_payload(thread: EmailThread, message: EmailMessage, subject: str, text: str, reading: AmazonEmailReading | None) -> dict[str, Any]:
    """What the API stores. Without a reading (model down) the email is kept as ``other`` with its text, so the
    user can see it arrived and the assistant can still read it; it is not re-read automatically."""
    base = _message_base(thread, message, subject, text)
    if reading is None:
        return {**base, "email_kind": "other", "order_number": None, "summary": "Email non letta: modello non disponibile.", "items": []}
    is_order = reading.email_kind == "order_confirmation" and bool(reading.order_number)
    items = [
        {
            "name": item.name[:300],
            "quantity": item.quantity if item.quantity and item.quantity > 0 else 1,
            "unit_price": item.unit_price,
            "line_total": item.line_total,
            "category": None if item.category in (None, "", "unknown") else item.category,
            "confidence": item.confidence,
        }
        for item in reading.items
    ] if is_order else []
    return {
        **base,
        "email_kind": reading.email_kind if reading.email_kind != "order_confirmation" or is_order else "other",
        "order_number": reading.order_number if is_order else None,
        "order_date": reading.order_date if is_order else None,
        "total": reading.total if is_order else None,
        "currency": (reading.currency or "EUR")[:3].upper(),
        "summary": reading.summary[:5000],
        "confidence": reading.confidence,
        "items": items,
    }


__all__ = ["EmailMessage", "EmailThread", "check_secret", "router", "target_workspace_id"]
