"""The model's reading of a document: what it is (``kind``), what it says (title, summary, facts) and its figures.

The taxonomy is not fixed in code. The prompt lists the kinds already present in the project and asks the model
to reuse one when it fits or to coin a short new snake_case label: the "sections" of the Documents page are
whatever the data holds. ``is_statement`` lets the upload route notice a bank statement that reached the document
path (a PDF whose layout we do not know) and send it to the import instead.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from pydantic import BaseModel, Field

from src.llm.base import LLMClient
from src.services.documents import analysis_excerpt

logger = logging.getLogger(__name__)

WELL_KNOWN_KINDS = [
    "f24", "busta_paga", "cu", "modello_730", "modello_redditi", "fattura", "ricevuta", "polizza", "contratto_affitto",
    "contratto", "mutuo", "prestito", "bolletta", "estratto_previdenziale", "fondo_pensione", "rendiconto_investimenti",
    "certificato", "lettera_banca", "preventivo", "altro",
]


class Fact(BaseModel):
    key: str = Field(description="snake_case identifier, e.g. codice_tributo, netto, lordo, premio, canone, periodo")
    label: str = Field(description="Short human label in the document's language")
    value: str = Field(description="The value as written, numbers with their unit or currency")


class DocumentAnalysis(BaseModel):
    is_statement: bool = Field(
        description="true ONLY for a bank, card or broker statement whose purpose is to list many account movements "
        "to import as transactions. A tax form, invoice, payslip, policy, contract or a single receipt is false."
    )
    kind: str = Field(description="snake_case label of the document type. Reuse one of the existing kinds when it fits, else coin a short new one (2-3 words max).")
    title: str = Field(description="A short title that identifies this document among others of the same kind, e.g. 'F24 IVA 2° trimestre 2026'")
    summary: str = Field(description="2-4 sentences in the document's language: what it is, who issued it, what it says, the key figures")
    issuer: Optional[str] = Field(default=None, description="Who issued it (bank, employer, agency, company)")
    document_date: Optional[str] = Field(default=None, description="The document's date, YYYY-MM-DD, or null")
    period_start: Optional[str] = Field(default=None, description="Start of the period it covers, YYYY-MM-DD, or null")
    period_end: Optional[str] = Field(default=None, description="End of the period it covers, YYYY-MM-DD, or null")
    due_date: Optional[str] = Field(default=None, description="Payment or expiry deadline, YYYY-MM-DD, or null")
    amount: Optional[float] = Field(default=None, description="The main total as a positive number (the amount paid/due/received), or null")
    currency: Optional[str] = Field(default=None, description="ISO 4217 code of amount, e.g. EUR")
    facts: List[Fact] = Field(default_factory=list, description="Up to 20 specific facts worth remembering (codes, periods, gross/net, rates, counterparties)")
    tags: List[str] = Field(default_factory=list, description="3 to 6 short lowercase tags")
    language: Optional[str] = Field(default=None, description="ISO 639-1 code of the document's language")
    confidence: float = Field(ge=0, le=1, description="How sure you are of kind and figures")


SYSTEM_PROMPT = """You read documents a person keeps for their personal finances, mostly Italian: F24 tax forms, payslips (busta paga), CU, 730, invoices and receipts, insurance policies, rental or loan contracts, utility bills, pension fund and broker reports, bank letters.
Return a structured reading. Rules:
- kind is a snake_case label. Prefer one of the existing kinds of this project when it fits; otherwise choose a short, general label a person would use as a folder name (e.g. 'f24', 'busta_paga', 'polizza'), never a one-off like 'f24_giugno_2026'.
- Dates are YYYY-MM-DD; when the document gives only a month, use its last day. amount is the single most important total, positive.
- facts are the specifics a person would want to find again: tax codes (codice tributo), periods, gross/net, premiums, rents, rates, policy or contract numbers, counterparties. No personal identifiers such as codice fiscale, IBAN or addresses.
- summary and labels in the document's language. Never invent figures: null when absent.
- is_statement is true only for a statement that lists many account movements to import; otherwise false."""


def _user_prompt(filename: str, text: str, existing_kinds: List[str]) -> str:
    kinds = sorted(set(k for k in existing_kinds if k)) or []
    known = ", ".join(kinds) if kinds else "(none yet)"
    suggestions = ", ".join(WELL_KNOWN_KINDS)
    return (
        f"File name: {filename}\n"
        f"Existing kinds in this project: {known}\n"
        f"Common kinds you may use when nothing existing fits: {suggestions}\n\n"
        f"Document text:\n\"\"\"\n{analysis_excerpt(text)}\n\"\"\""
    )


async def analyze_document(llm: LLMClient, filename: str, text: str, existing_kinds: List[str]) -> DocumentAnalysis:
    """One structured call. Raises ``LLMError`` when the provider is unavailable (the caller keeps the file anyway)."""
    return await llm.structured(SYSTEM_PROMPT, _user_prompt(filename, text, existing_kinds), DocumentAnalysis)


__all__ = ["DocumentAnalysis", "Fact", "WELL_KNOWN_KINDS", "analyze_document"]
