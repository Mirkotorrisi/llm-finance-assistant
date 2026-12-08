"""Reading an uploaded file as a *document* (context for the assistant) rather than as a statement.

Two jobs here, both pure and offline:

* ``extract_text``: the plain text of a PDF (``pypdf``), a text-like file or a ``.docx``. Images and scans are not
  read yet (no OCR, no vision): the upload says so instead of storing a blind file.
* ``sniff_upload``: what the file looks like before any model sees it. Spreadsheets, CSV/HTML tables and the broker
  PDFs we know are statements; a PDF we do not know is ``unknown_pdf`` and the model decides (``is_statement`` in
  the analysis); anything else is a document.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from typing import List, Optional, Tuple

from pypdf import PdfReader

from src.services.file_processor import FileProcessor, FileValidationError

MAX_TEXT_CHARS = 200_000
IMAGE_SIGNATURES = (b"\xff\xd8\xff", b"\x89PNG", b"GIF8", b"RIFF", b"II*\x00", b"MM\x00*", b"BM")


class UnsupportedDocument(Exception):
    """The file cannot be read as text (an image, a scan, an unknown binary)."""


@dataclass
class Sniff:
    verdict: str  # statement | unknown_pdf | document | unsupported
    format: str  # pdf | docx | xlsx | xls | html | text | image | binary
    reason: str = ""


def _is_image(raw: bytes) -> bool:
    return any(raw.startswith(sig) for sig in IMAGE_SIGNATURES)


def _docx_text(raw: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        xml = zf.read("word/document.xml").decode("utf-8", errors="replace")
    xml = re.sub(r"</w:p>", "\n", xml)
    xml = re.sub(r"<w:tab/>", "\t", xml)
    return re.sub(r"<[^>]+>", "", xml)


def _pdf_pages(raw: bytes) -> List[str]:
    reader = PdfReader(io.BytesIO(raw))
    pages: List[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return pages


def detect_format(filename: str, raw: bytes) -> str:
    if _is_image(raw):
        return "image"
    if raw[:2] == b"PK":
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                names = set(zf.namelist())
        except zipfile.BadZipFile:
            return "binary"
        if "word/document.xml" in names:
            return "docx"
        if any(n.startswith("xl/") for n in names):
            return "xlsx"
        return "binary"
    sniffed = FileProcessor.sniff_format(raw)
    if sniffed == "text":
        # binary we do not know (NUL bytes) is not text
        if b"\x00" in raw[:4096]:
            return "binary"
    return sniffed


def extract_text(filename: str, raw: bytes) -> Tuple[str, int]:
    """(text, pages). Raises ``UnsupportedDocument`` for images, scans without a text layer and unknown binaries."""
    fmt = detect_format(filename, raw)
    if fmt == "image":
        raise UnsupportedDocument("Images and photos are not read yet: upload a PDF or a text file.")
    if fmt == "binary":
        raise UnsupportedDocument(f"The file {filename!r} is not a PDF, a text file or a Word document.")
    if fmt == "pdf":
        try:
            pages = _pdf_pages(raw)
        except Exception as exc:  # noqa: BLE001
            raise UnsupportedDocument(f"The PDF could not be read: {exc}") from exc
        text = "\n\n--- page break ---\n\n".join(p for p in pages if p.strip())
        if not text.strip():
            raise UnsupportedDocument("The PDF has no text layer (a scan): it cannot be read yet.")
        return text[:MAX_TEXT_CHARS], len(pages)
    if fmt == "docx":
        try:
            return _docx_text(raw)[:MAX_TEXT_CHARS], 1
        except Exception as exc:  # noqa: BLE001
            raise UnsupportedDocument(f"The Word document could not be read: {exc}") from exc
    if fmt in ("xlsx", "xls", "html"):
        try:
            grid = FileProcessor.read_grid(raw)
        except Exception as exc:  # noqa: BLE001
            raise UnsupportedDocument(f"The table could not be read: {exc}") from exc
        lines = ["\t".join("" if c is None else str(c) for c in row) for row in grid]
        return "\n".join(lines)[:MAX_TEXT_CHARS], 1
    return FileProcessor._decode(raw)[:MAX_TEXT_CHARS], 1


def _looks_tabular_statement(raw: bytes) -> bool:
    """A text/HTML/spreadsheet file with a heading row of date/description/amount is a statement table."""
    try:
        rows = FileProcessor.extract_tabular(raw)
    except FileValidationError:
        return False
    except Exception:  # noqa: BLE001
        return False
    return len(rows) > 0


def sniff_upload(filename: str, raw: bytes) -> Sniff:
    """Decide, without a model, what an upload is. ``unknown_pdf`` means: ask the model."""
    fmt = detect_format(filename, raw)
    if fmt == "image":
        return Sniff("unsupported", fmt, "images are not read yet")
    if fmt == "binary":
        return Sniff("unsupported", fmt, "unknown binary file")
    if fmt in ("xlsx", "xls", "html", "text"):
        if _looks_tabular_statement(raw):
            return Sniff("statement", fmt, "a table with date, description and amount columns")
        return Sniff("document", fmt)
    if fmt == "docx":
        return Sniff("document", fmt)
    # PDF: a broker/savings layout we know is a statement; anything else the model decides
    try:
        pages = _pdf_pages(raw)
    except Exception:  # noqa: BLE001
        return Sniff("unsupported", fmt, "the PDF could not be read")
    text = "\n".join(pages)
    if not text.strip():
        return Sniff("unsupported", fmt, "the PDF has no text layer")
    from src.services.broker_statements import detect as detect_known_statement

    if detect_known_statement(text):
        return Sniff("statement", fmt, "a known broker statement layout")
    return Sniff("unknown_pdf", fmt)


def analysis_excerpt(text: str, limit: int = 30_000) -> str:
    """What the model reads: the beginning of the document (the identity of a document is on its first pages) and
    the end (totals, signatures) when it is long."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.8)
    return text[:head] + "\n\n[...]\n\n" + text[-(limit - head):]


__all__ = ["Sniff", "UnsupportedDocument", "analysis_excerpt", "detect_format", "extract_text", "sniff_upload"]
