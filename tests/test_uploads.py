"""One upload entry point: statements go to the import, everything else becomes a document the model reads.

The finance API and the LLM are in-memory fakes; the PDFs are built by hand (pypdf reads their text layer).
"""

import base64
import io
import zlib

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app import app
from src.llm import LLMClient, LLMError
from src.llm.documents import DocumentAnalysis
from src.services.documents import detect_format, extract_text, sniff_upload


def make_pdf(*lines: str) -> bytes:
    """A minimal one-page PDF with a text layer (Helvetica), the kind pypdf extracts text from."""
    content = "BT /F1 11 Tf 40 760 Td 14 TL " + " ".join(f"({line}) Tj T*" for line in lines) + " ET"
    stream = content.encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


F24_PDF = make_pdf("MODELLO F24 - AGENZIA DELLE ENTRATE", "Codice tributo 6032 periodo 06/2026", "Saldo finale EURO 1.240,00",
                   "Data versamento 16/06/2026")
CSV = b"""date,description,amount,currency
2026-01-15,Test Grocery,-50.00,EUR
2026-01-16,NETFLIX.COM,-12.99,EUR"""
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


class FakeApi:
    def __init__(self):
        self.documents: list[dict] = []
        self.kinds: list[dict] = [{"kind": "busta_paga", "count": 2}]
        self.import_requests: list[dict] = []
        self.transactions: list[dict] = []
        self.blueprint: dict = {}

    async def request(self, method, path, json=None, params=None):
        if (method, path) == ("GET", "/api/documents/kinds"):
            return self.kinds
        if (method, path) == ("POST", "/api/documents"):
            doc = {**json, "id": len(self.documents) + 1, "duplicate": False, "linked_transaction_ids": [7] if json.get("amount") == 1240.0 else []}
            doc.pop("content_base64")
            self.documents.append(doc)
            return doc
        raise AssertionError(f"unexpected request {method} {path}")

    async def call_tool(self, name, args):  # the statement import's slice
        if name == "get_distinct_categories":
            return []
        if name == "get_merchant_rules":
            return []
        if name == "get_blueprint":
            return {"blueprint": self.blueprint}
        if name == "resolve_merchants":
            return [{"description": d, "category": None} for d in args["descriptions"]]
        if name == "import_statement":
            self.import_requests.append(args)
            added = [{**row, "id": i + 1, "account_id": args["account_id"], "reviewed": False} for i, row in enumerate(args["transactions"])]
            self.transactions.extend(added)
            return {"batch_id": 1, "row_count": len(added), "added_count": len(added), "skipped_count": 0, "invalid_rows": [],
                    "duplicate_file": False, "transfers_detected": 0, "transactions": added}
        raise AssertionError(f"unexpected tool {name}")


class StubLLM(LLMClient):
    name = "stub"

    def __init__(self, fail=False, is_statement=False):
        self.fail, self.is_statement, self.prompts = fail, is_statement, []

    async def structured(self, system, user, schema: type[BaseModel], *, temperature=0.0):
        self.prompts.append(user)
        if self.fail:
            raise LLMError("provider down")
        if schema is DocumentAnalysis:
            return DocumentAnalysis(
                is_statement=self.is_statement, kind="F24", title="F24 IVA giugno 2026",
                summary="Versamento IVA del secondo trimestre 2026.", issuer="Agenzia delle Entrate",
                document_date="2026-06-16", due_date="2026-06-16", period_start="2026-04-01", period_end="2026-06-30",
                amount=1240.0, currency="EUR", facts=[{"key": "codice_tributo", "label": "Codice tributo", "value": "6032"}],
                tags=["iva", "tasse"], language="it", confidence=0.92,
            )
        # the transaction categorizer: everything "other"
        listing = user.split("Items:\n")[1] if "Items:\n" in user else ""
        items = [{"index": int(line.split(")")[0]), "category": "other"} for line in listing.splitlines() if ")" in line.split(" ")[0]]
        return schema.model_validate({"items": items})

    async def web_search(self, prompt):
        return ""


@pytest.fixture
def env(monkeypatch):
    api, llm = FakeApi(), StubLLM()

    async def fake_get_api_client():
        return api

    monkeypatch.setattr("src.routes.uploads.get_api_client", fake_get_api_client)
    monkeypatch.setattr("src.routes.uploads.get_llm_client", lambda: llm)
    monkeypatch.setattr("src.routes.statements.get_api_client", fake_get_api_client)
    monkeypatch.setattr("src.routes.statements.get_llm_client", lambda: llm)
    monkeypatch.setattr("src.services.transaction_parser.get_llm_client", lambda: llm)
    return TestClient(app), api, llm


def upload(client, name, content, mime="application/octet-stream", **data):
    res = client.post("/uploads", files={"file": (name, io.BytesIO(content), mime)}, data=data)
    assert res.status_code == 200, res.text
    return client.get(f"/uploads/jobs/{res.json()['job_id']}").json()


# ── pure helpers ─────────────────────────────────────────────────────────────

def test_formats_are_sniffed_from_the_content():
    assert detect_format("x.pdf", F24_PDF) == "pdf"
    assert detect_format("photo.jpg", b"\xff\xd8\xff\xe0" + b"\x00" * 10) == "image"
    assert detect_format("x.png", PNG) == "image"
    assert detect_format("x.csv", CSV) == "text"
    assert detect_format("x.bin", b"\x00\x01\x02" * 100) == "binary"


def test_extract_text_reads_the_pdf_text_layer_and_refuses_images():
    text, pages = extract_text("f24.pdf", F24_PDF)
    assert "Codice tributo 6032" in text and pages == 1
    with pytest.raises(Exception, match="Images"):
        extract_text("x.png", PNG)
    with pytest.raises(Exception, match="no text layer"):
        extract_text("scan.pdf", make_pdf())


def test_sniff_tells_statements_from_documents():
    assert sniff_upload("movimenti.csv", CSV).verdict == "statement"
    assert sniff_upload("note.txt", b"Appunti sul mutuo: rata 650 al mese").verdict == "document"
    assert sniff_upload("f24.pdf", F24_PDF).verdict == "unknown_pdf"
    assert sniff_upload("x.png", PNG).verdict == "unsupported"
    revolut = "Deposito senza vincoli\nInteressi netti pagati 0,12\n"
    assert sniff_upload("rev.pdf", make_pdf(*revolut.splitlines())).verdict == "statement"


# ── the route ────────────────────────────────────────────────────────────────

def test_a_pdf_the_model_reads_as_a_document_is_stored_with_its_reading(env):
    client, api, llm = env
    job = upload(client, "f24-giugno.pdf", F24_PDF, "application/pdf")
    assert job["status"] == "complete" and job["mode"] == "document", job
    doc = job["result"]["document"]
    assert doc["kind"] == "F24" and doc["title"] == "F24 IVA giugno 2026" and doc["amount"] == 1240.0
    assert doc["facts"] == [{"key": "codice_tributo", "label": "Codice tributo", "value": "6032"}]
    assert doc["analysis_source"] == "ai" and doc["status"] == "ready"
    assert "Codice tributo 6032" in doc["text"]
    assert job["result"]["linked_transactions"] == 1
    # the file reached the API intact, and the model saw the existing kinds of the project
    stored = api.documents[0]
    assert stored["content_type"] == "application/pdf"
    assert "busta_paga" in llm.prompts[0] and "Codice tributo" in llm.prompts[0]


def test_the_file_bytes_travel_in_base64(env, monkeypatch):
    client, api, _ = env
    captured = {}
    original = api.request

    async def spy(method, path, json=None, params=None):
        if path == "/api/documents":
            captured["content"] = base64.b64decode(json["content_base64"])
        return await original(method, path, json, params)

    monkeypatch.setattr(api, "request", spy)
    upload(client, "f24.pdf", F24_PDF, "application/pdf")
    assert captured["content"] == F24_PDF


def test_a_csv_is_a_statement_and_needs_an_account_first(env):
    client, api, _ = env
    job = upload(client, "movimenti.csv", CSV, "text/csv")
    assert job["status"] == "needs_account" and job["mode"] == "statement"
    assert "date, description and amount" in job["detected"]["reason"]
    assert api.documents == [] and api.import_requests == []

    job = upload(client, "movimenti.csv", CSV, "text/csv", account_id=3)
    assert job["status"] == "complete" and job["mode"] == "statement", job
    assert job["result"]["transactions_added"] == 2 and api.import_requests[0]["account_id"] == 3


def test_a_pdf_the_model_calls_a_statement_asks_for_the_account_and_the_ui_can_insist(env):
    client, api, llm = env
    llm.is_statement = True
    job = upload(client, "estratto.pdf", F24_PDF, "application/pdf")
    assert job["status"] == "needs_account" and job["detected"]["title"] == "F24 IVA giugno 2026"
    assert api.documents == []
    # the user says it is a document after all
    job = upload(client, "estratto.pdf", F24_PDF, "application/pdf", treat_as="document")
    assert job["status"] == "complete" and job["mode"] == "document" and len(api.documents) == 1


def test_with_the_model_down_the_file_is_kept_and_the_reading_is_marked_missing(env):
    client, api, llm = env
    llm.fail = True
    job = upload(client, "f24.pdf", F24_PDF, "application/pdf")
    assert job["status"] == "complete"
    doc = job["result"]["document"]
    assert doc["status"] == "failed" and doc["analysis_source"] == "none" and doc["kind"] == "other"
    assert doc["title"] == "f24.pdf" and "Codice tributo" in doc["text"]
    assert "provider down" in job["result"]["analysis_error"]


def test_images_and_unknown_files_are_refused_with_a_clear_message(env):
    client, api, _ = env
    job = upload(client, "foto.png", PNG, "image/png")
    assert job["status"] == "error" and "Images and photos" in job["error"]
    job = upload(client, "x.bin", b"\x00\x01" * 200)
    assert job["status"] == "error" and "Unsupported file" in job["error"]
    assert api.documents == []


def test_a_text_note_is_a_document_and_a_bad_treat_as_is_refused(env):
    client, api, _ = env
    job = upload(client, "note.txt", b"Appunti: la rata del mutuo e' 650 euro al mese", "text/plain")
    assert job["status"] == "complete" and job["mode"] == "document"
    res = client.post("/uploads", files={"file": ("a.txt", io.BytesIO(b"x"), "text/plain")}, data={"treat_as": "weird"})
    assert res.status_code == 422
    assert client.get("/uploads/jobs/nope").status_code == 404
