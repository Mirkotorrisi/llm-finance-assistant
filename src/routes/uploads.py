"""One upload entry point: the app reads the file and decides what it is.

``POST /uploads`` takes any file. A spreadsheet, a CSV/HTML table or a broker PDF we know is a **statement** and goes
through the statement import (it needs the account: without ``account_id`` the job answers ``needs_account`` and the
UI asks). Anything else is a **document**: its text is read, the model says what it is (kind, title, summary, facts,
figures) and the file is stored in the API with that reading. A PDF whose layout we do not know is shown to the
model first: if it says it is a statement, the job answers ``needs_account`` as well. ``treat_as`` (auto | statement |
document) lets the UI override the decision when it resubmits.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import mimetypes
from typing import Any, Dict, Optional
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Header, HTTPException, UploadFile

from src.api_client import get_api_client, request_context
from src.auth import Identity, current_identity, effective_user_id
from src.llm import LLMError, get_llm_client
from src.llm.documents import DocumentAnalysis, analyze_document
from src.routes import statements
from src.services.documents import UnsupportedDocument, extract_text, sniff_upload
from src.uploads import read_upload

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/uploads", tags=["uploads"])

TREAT_AS = ("auto", "statement", "document")
_jobs: Dict[str, Dict[str, Any]] = {}


@router.post("", summary="Upload any file: a statement is imported, anything else becomes a document")
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    account_id: Optional[int] = Form(default=None, description="The account a statement belongs to (statements only)"),
    treat_as: str = Form(default="auto", description="auto | statement | document"),
    x_workspace_id: Optional[int] = Header(default=None),
    x_user_id: Optional[str] = Header(default=None),
    identity: Identity = Depends(current_identity),
) -> Dict[str, str]:
    if treat_as not in TREAT_AS:
        raise HTTPException(status_code=422, detail=f"treat_as must be one of {', '.join(TREAT_AS)}")
    x_user_id = effective_user_id(identity, x_user_id)
    content = await read_upload(file)
    filename = file.filename or "upload"
    content_type = file.content_type or mimetypes.guess_type(filename)[0] or "application/octet-stream"
    logger.info("Received upload: %s, %d bytes, treat_as=%s", filename, len(content), treat_as)
    job_id = str(uuid4())
    _jobs[job_id] = {"status": "processing", "step": "queued", "mode": None, "filename": filename}
    background_tasks.add_task(_process, job_id, filename, content_type, content, account_id, treat_as, x_workspace_id, x_user_id)
    return {"job_id": job_id}


@router.get("/jobs/{job_id}", summary="Poll an upload job")
async def get_job(job_id: str) -> Dict[str, Any]:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    delegate = job.get("statement_job_id")
    if delegate:
        inner = statements._jobs.get(delegate) or {"status": "error", "error": "Statement job lost"}
        return {**inner, "mode": "statement", "filename": job.get("filename")}
    return job


async def _process(
    job_id: str, filename: str, content_type: str, content: bytes, account_id: Optional[int], treat_as: str,
    workspace_id: Optional[int], user_id: Optional[str],
) -> None:
    with request_context(workspace_id, user_id):
        try:
            await _run_upload_job(job_id, filename, content_type, content, account_id, treat_as)
        except Exception as exc:  # noqa: BLE001
            logger.error("Upload job %s failed: %s", job_id, exc, exc_info=True)
            _jobs[job_id] = {"status": "error", "mode": _jobs.get(job_id, {}).get("mode"), "error": f"Error processing file: {exc}", "filename": filename}


async def _run_statement(job_id: str, filename: str, content: bytes, account_id: Optional[int], detected: Dict[str, Any]) -> None:
    if account_id is None:
        _jobs[job_id] = {"status": "needs_account", "mode": "statement", "detected": detected, "filename": filename}
        return
    inner_id = str(uuid4())
    statements._jobs[inner_id] = {"status": "processing", "step": "queued", "completed_chunks": 0, "total_chunks": 0}
    _jobs[job_id].update({"mode": "statement", "statement_job_id": inner_id})
    await statements._run_statement_job(inner_id, filename, content, account_id)


async def _run_upload_job(
    job_id: str, filename: str, content_type: str, content: bytes, account_id: Optional[int], treat_as: str
) -> None:
    _jobs[job_id]["step"] = "inspecting"
    sniff = await asyncio.to_thread(sniff_upload, filename, content)

    if treat_as == "statement" or (treat_as == "auto" and sniff.verdict == "statement"):
        await _run_statement(job_id, filename, content, account_id, {"reason": sniff.reason, "format": sniff.format})
        return

    if sniff.verdict == "unsupported" and treat_as != "document":
        _jobs[job_id] = {"status": "error", "mode": None, "error": _unsupported_message(sniff.reason), "filename": filename}
        return

    # ── document path ──────────────────────────────────────────────────────────
    _jobs[job_id].update({"mode": "document", "step": "extracting"})
    try:
        text, pages = await asyncio.to_thread(extract_text, filename, content)
    except UnsupportedDocument as exc:
        _jobs[job_id] = {"status": "error", "mode": "document", "error": str(exc), "filename": filename}
        return

    api = await get_api_client()
    try:
        kinds = await api.request("GET", "/api/documents/kinds")
        existing_kinds = [k["kind"] for k in kinds or []]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read the existing document kinds: %s", exc)
        existing_kinds = []

    _jobs[job_id]["step"] = "reading"
    analysis: Optional[DocumentAnalysis] = None
    analysis_error: Optional[str] = None
    try:
        analysis = await analyze_document(get_llm_client(), filename, text, existing_kinds)
    except LLMError as exc:
        analysis_error = str(exc)
        logger.warning("Document analysis unavailable for %s: %s", filename, exc)

    if analysis is not None and analysis.is_statement and treat_as == "auto" and sniff.verdict == "unknown_pdf":
        await _run_statement(
            job_id, filename, content, account_id,
            {"reason": "the model read it as a bank statement", "format": sniff.format, "title": analysis.title, "issuer": analysis.issuer},
        )
        return

    _jobs[job_id]["step"] = "saving"
    payload: Dict[str, Any] = {
        "filename": filename,
        "content_type": content_type,
        "content_base64": base64.b64encode(content).decode("ascii"),
        "text": text,
        "link_transactions": True,
    }
    if analysis is not None:
        payload.update({
            "kind": analysis.kind or "other",
            "title": analysis.title or filename,
            "summary": analysis.summary or "",
            "issuer": analysis.issuer,
            "document_date": analysis.document_date,
            "period_start": analysis.period_start,
            "period_end": analysis.period_end,
            "due_date": analysis.due_date,
            "amount": analysis.amount,
            "currency": (analysis.currency or None),
            "facts": [f.model_dump() for f in analysis.facts][:200],
            "tags": analysis.tags[:50],
            "confidence": analysis.confidence,
            "status": "ready",
            "analysis_source": "ai",
        })
    else:
        payload.update({"kind": "other", "title": filename, "summary": "", "status": "failed", "analysis_source": "none"})

    document = await api.request("POST", "/api/documents", json=_clean_dates(payload))
    result: Dict[str, Any] = {
        "document": document,
        "duplicate": bool(document.get("duplicate")),
        "pages": pages,
        "linked_transactions": len(document.get("linked_transaction_ids") or []),
    }
    if analysis_error:
        result["analysis_error"] = analysis_error
    _jobs[job_id] = {"status": "complete", "mode": "document", "result": result, "filename": filename}


def _clean_dates(payload: Dict[str, Any]) -> Dict[str, Any]:
    """The model sometimes writes an empty string or a bare year where a date goes: the API wants a date or null."""
    import re

    for key in ("document_date", "period_start", "period_end", "due_date"):
        value = payload.get(key)
        if value is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value)):
            payload[key] = None
    if payload.get("currency") and not re.fullmatch(r"[A-Za-z]{3}", str(payload["currency"])):
        payload["currency"] = None
    return payload


def _unsupported_message(reason: str) -> str:
    if "image" in reason:
        return "Images and photos are not read yet: export the document as a PDF (or upload a PDF, CSV or Excel file)."
    if "text layer" in reason:
        return "This PDF is a scan without text: it cannot be read yet. Export it again with text, or type its content."
    return f"Unsupported file: {reason}. Upload a PDF, a text, CSV or Excel file, or a Word document."


__all__ = ["router"]
