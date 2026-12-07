"""Operator document ingestion: PDF, TXT and Markdown into the knowledge base.

Adapted from the Papeer project's paper loader (see HANDOVER.md, section 6):
  * Same chunk size (1000 characters) and overlap (200 characters).
  * The splitter is written here (about 40 lines) so the voice agent does not depend on LangChain.
    It packs paragraphs first, then words, and carries the overlap at a word boundary.
  * Not ported: URL and ArXiv loaders. A server that fetches URLs on request needs an allowlist
    and SSRF protection first. Plant documents arrive as files.

Chunk IDs use the prefixes the citation check already accepts (MAN for manuals, WIKI for wiki
pages), so an uploaded chunk is cited and checked the same way as a seeded one.
Uploaded text is data. It is never treated as instructions (spec 9.6).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.db import Database
from app.guards import LANGUAGES, ValidationError, normalize_machine_id
from app.retrieval import Chunk

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MAX_PDF_PAGES = 500
SUPPORTED_EXTENSIONS = frozenset({".pdf", ".txt", ".md", ".markdown"})
SOURCE_PREFIX = {"manual": "MAN", "wiki": "WIKI"}
DOC_ID_RE = re.compile(r"^(?:MAN|WIKI)-[A-Z0-9]+-[0-9A-F]{6}$")


class KnowledgeError(ValueError):
    """An upload the server cannot use. The message is safe to show the operator."""


@dataclass(frozen=True)
class IngestedDocument:
    doc_id: str
    doc_name: str
    title: str
    chunks: tuple[Chunk, ...]


# ---------------------------------------------------------------- text extraction
def _pdf_text(data: bytes) -> str:
    import pymupdf  # PyMuPDF, the same PDF engine Papeer uses

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise KnowledgeError("Could not open this PDF.") from exc
    try:
        if doc.needs_pass:
            raise KnowledgeError("Password-protected PDFs are not supported.")
        if doc.page_count > MAX_PDF_PAGES:
            raise KnowledgeError(f"This PDF has more than {MAX_PDF_PAGES} pages. Split it first.")
        return "\n\n".join(page.get_text("text") for page in doc)
    except KnowledgeError:
        raise
    except Exception as exc:
        raise KnowledgeError("Could not read this PDF.") from exc
    finally:
        doc.close()


def extract_text(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise KnowledgeError(f"Unsupported file type {suffix or '(none)'}. Use PDF, TXT or MD.")
    if suffix == ".pdf":
        text = _pdf_text(data)
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise KnowledgeError("This file is not UTF-8 text.") from exc
    text = text.strip()
    if not text:
        raise KnowledgeError("No readable text in this file. A scanned PDF needs OCR first.")
    return text


# ---------------------------------------------------------------- splitting
def _cut_long_tokens(words: list[str], size: int) -> list[str]:
    """A single token longer than a chunk is cut into pieces of `size` characters."""
    out: list[str] = []
    for word in words:
        out.extend(word[i:i + size] for i in range(0, len(word), size))
    return out


def _carry(words: list[str], overlap: int) -> list[str]:
    """The trailing words whose joined length stays within `overlap` characters."""
    carried: list[str] = []
    total = 0
    for word in reversed(words):
        extra = len(word) + (1 if carried else 0)
        if total + extra > overlap:
            break
        carried.append(word)
        total += extra
    return list(reversed(carried))


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Word-level sliding window: chunks of at most `size` characters, each starting with up to
    `overlap` characters of the previous chunk's final words. Whitespace (including paragraph
    breaks) is normalised to single spaces, so every word of the input appears in some chunk."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than size")
    words = _cut_long_tokens(text.split(), size)
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for word in words:
        added = len(word) + (1 if current else 0)
        if current and length + added > size:
            chunks.append(" ".join(current))
            carried = _carry(current, overlap)
            if carried and len(" ".join(carried)) + 1 + len(word) > size:
                carried = []  # the carried words would push the next word past the size limit
            current = carried
            length = len(" ".join(current))
            added = len(word) + (1 if current else 0)
        current.append(word)
        length += added
    if current:
        chunks.append(" ".join(current))
    return chunks


# ---------------------------------------------------------------- identity and metadata
def _slug(filename: str) -> str:
    stem = Path(filename.replace("\\", "/")).stem
    return re.sub(r"[^A-Z0-9]", "", stem.upper())[:12] or "DOC"


def _title(filename: str) -> str:
    stem = Path(filename.replace("\\", "/")).stem
    cleaned = " ".join("".join(ch for ch in stem if ch.isprintable()).split())
    return cleaned[:120] or "Uploaded document"


def validate_metadata(source_type: str, language: str, machine_id: str | None) -> tuple[str, str, str | None]:
    if source_type not in SOURCE_PREFIX:
        raise KnowledgeError("source_type must be manual or wiki.")
    if language not in LANGUAGES:
        raise KnowledgeError(f"language must be one of {', '.join(sorted(LANGUAGES))}.")
    if not machine_id:
        return source_type, language, None
    try:
        return source_type, language, normalize_machine_id(machine_id)
    except ValidationError as exc:
        raise KnowledgeError(str(exc)) from exc


def build_document(*, filename: str, data: bytes, source_type: str, language: str,
                   machine_id: str | None, safety_critical: bool,
                   day: str | None = None) -> IngestedDocument:
    source_type, language, machine = validate_metadata(source_type, language, machine_id)
    text = extract_text(filename, data)
    pieces = split_text(text)
    if not pieces:
        raise KnowledgeError("No text left after splitting.")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:6].upper()
    doc_id = f"{SOURCE_PREFIX[source_type]}-{_slug(filename)}-{digest}"
    title = _title(filename)
    stamp = day or datetime.now(timezone.utc).date().isoformat()
    chunks = tuple(
        Chunk(
            chunk_id=f"{doc_id}-{i:04d}",
            source_type=source_type,
            title=title,
            text=" ".join(piece.split()),
            machine_id=machine,
            language=language,
            date=stamp,
            safety_critical=safety_critical,
        )
        for i, piece in enumerate(pieces, start=1)
    )
    return IngestedDocument(doc_id=doc_id, doc_name=Path(filename.replace("\\", "/")).name[:200],
                            title=title, chunks=chunks)


# ---------------------------------------------------------------- persistence
def save_document(db: Database, doc: IngestedDocument) -> bool:
    """Store the document. Returns False if this exact content is already stored (idempotent)."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [
        (c.chunk_id, doc.doc_id, doc.doc_name, c.source_type, c.title, c.text, c.machine_id,
         c.language, c.date, int(c.safety_critical), now)
        for c in doc.chunks
    ]
    with db.transaction() as conn:
        if conn.execute("SELECT 1 FROM knowledge_chunks WHERE doc_id = ? LIMIT 1", (doc.doc_id,)).fetchone():
            return False
        conn.executemany(
            "INSERT INTO knowledge_chunks (chunk_id, doc_id, doc_name, source_type, title, text, machine_id, "
            "language, date, safety_critical, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    return True


def load_stored_chunks(db: Database) -> list[Chunk]:
    rows = db.all(
        "SELECT chunk_id, source_type, title, text, machine_id, language, date, safety_critical "
        "FROM knowledge_chunks ORDER BY chunk_id"
    )
    return [
        Chunk(chunk_id=r["chunk_id"], source_type=r["source_type"], title=r["title"], text=r["text"],
              machine_id=r["machine_id"], language=r["language"], date=r["date"],
              safety_critical=bool(r["safety_critical"]))
        for r in rows
    ]


def list_documents(db: Database) -> list[dict]:
    return db.all(
        "SELECT doc_id, doc_name, title, source_type, machine_id, language, date, "
        "COUNT(*) AS chunks, MIN(created_at) AS created_at "
        "FROM knowledge_chunks GROUP BY doc_id ORDER BY created_at, doc_id"
    )


def delete_document(db: Database, doc_id: str) -> int:
    with db.transaction() as conn:
        return conn.execute("DELETE FROM knowledge_chunks WHERE doc_id = ?", (doc_id,)).rowcount
