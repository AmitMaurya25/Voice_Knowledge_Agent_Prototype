"""Document upload: splitting, extraction, IDs, persistence, the admin gate, and retrieval of uploaded text."""

import dataclasses
import json

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.config import ROOT_DIR
from app.db import Database
from app.guards import extract_citations
from app.knowledge import (CHUNK_OVERLAP, CHUNK_SIZE, KnowledgeError, build_document, delete_document,
                           extract_text, list_documents, load_stored_chunks, save_document, split_text)
from app.main import create_app
from app.retrieval import HybridRetriever, load_chunks
from tests.support import make_settings

MANUAL = (
    "Hydraulic press HP-2 pressure drop: check the accumulator precharge first. Close the isolation valve, "
    "bleed the line to zero pressure, then verify the precharge with the gauge before you restart the press. "
    "Record the reading in the log."
)


def make_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


# ---------------------------------------------------------------- splitting
def test_chunks_respect_size_and_keep_every_word():
    text = " ".join(f"w{i}" for i in range(3000))
    chunks = split_text(text)
    assert all(len(c) <= CHUNK_SIZE for c in chunks)
    original = text.split()
    seen = set(" ".join(chunks).split())
    assert set(original) <= seen


def test_consecutive_chunks_overlap_by_about_the_configured_amount():
    text = " ".join(f"word{i:04d}" for i in range(800))
    chunks = split_text(text)
    assert len(chunks) > 2
    for prev, nxt in zip(chunks, chunks[1:]):
        prev_words, next_words = prev.split(), nxt.split()
        # the longest run of words that ends the previous chunk and starts the next one
        shared = next(
            (" ".join(prev_words[-k:]) for k in range(min(len(prev_words), len(next_words)), 0, -1)
             if prev_words[-k:] == next_words[:k]),
            "",
        )
        assert 100 <= len(shared) <= CHUNK_OVERLAP, f"overlap was {len(shared)} characters"


def test_overlong_token_is_cut_not_dropped():
    chunks = split_text("x" * (CHUNK_SIZE * 2 + 5))
    assert "".join(chunks) == "x" * (CHUNK_SIZE * 2 + 5)


def test_empty_and_short_text():
    assert split_text("   \n\n  ") == []
    assert split_text("short note") == ["short note"]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        split_text("abc", size=10, overlap=10)


# ---------------------------------------------------------------- extraction
def test_text_and_markdown_are_read_as_utf8():
    assert extract_text("notes.txt", "M-14 गियरबॉक्स".encode("utf-8")) == "M-14 गियरबॉक्स"
    assert extract_text("sop.md", b"# SOP\nStop the feed.") == "# SOP\nStop the feed."


def test_pdf_text_is_extracted():
    text = extract_text("press.pdf", make_pdf(MANUAL))
    assert "HP-2" in text and "accumulator" in text


@pytest.mark.parametrize("filename, data, message", [
    ("photo.png", b"\x89PNG", "Unsupported file type"),
    ("notes.txt", b"\xff\xfe\x00bad", "not UTF-8"),
    ("empty.txt", b"   ", "No readable text"),
    ("broken.pdf", b"not a pdf", "Could not open"),
    ("blank.pdf", make_pdf(""), "No readable text"),
])
def test_unusable_uploads_are_refused_with_a_clear_reason(filename, data, message):
    with pytest.raises(KnowledgeError, match=message):
        extract_text(filename, data)


# ---------------------------------------------------------------- identity and metadata
def test_uploaded_chunk_ids_pass_the_citation_check():
    doc = build_document(filename="Press Manual.pdf", data=make_pdf(MANUAL), source_type="manual",
                         language="en", machine_id="hp-2", safety_critical=True, day="2026-12-07")
    assert doc.doc_id.startswith("MAN-PRESSMANUAL-") and doc.chunks
    for chunk in doc.chunks:
        assert extract_citations(chunk.chunk_id) == {chunk.chunk_id}
    assert doc.chunks[0].machine_id == "HP-2"
    assert doc.chunks[0].safety_critical is True
    assert doc.chunks[0].date == "2026-12-07"


def test_same_content_gives_the_same_document_id():
    a = build_document(filename="a.txt", data=b"same words", source_type="manual", language="en",
                       machine_id=None, safety_critical=False)
    b = build_document(filename="a.txt", data=b"same words", source_type="manual", language="en",
                       machine_id=None, safety_critical=False)
    assert a.doc_id == b.doc_id


@pytest.mark.parametrize("kwargs, message", [
    ({"source_type": "ticket"}, "source_type"),
    ({"language": "klingon"}, "language"),
    ({"machine_id": "M14!!"}, "machine_id"),
])
def test_bad_metadata_is_refused(kwargs, message):
    base = dict(filename="a.txt", data=b"text", source_type="manual", language="en",
                machine_id=None, safety_critical=False)
    with pytest.raises(KnowledgeError, match=message):
        build_document(**{**base, **kwargs})


# ---------------------------------------------------------------- persistence
def test_save_is_idempotent_and_delete_removes_rows():
    db = Database(":memory:")
    doc = build_document(filename="a.txt", data=MANUAL.encode(), source_type="manual", language="en",
                         machine_id=None, safety_critical=False)
    assert save_document(db, doc) is True
    assert save_document(db, doc) is False  # same content again: nothing new stored
    assert len(load_stored_chunks(db)) == len(doc.chunks)
    assert list_documents(db)[0]["chunks"] == len(doc.chunks)
    assert delete_document(db, doc.doc_id) == len(doc.chunks)
    assert load_stored_chunks(db) == []


# ---------------------------------------------------------------- retrieval of uploaded text
def test_uploaded_chunks_are_retrievable_after_add_and_gone_after_remove(tmp_path):
    settings = make_settings()
    seed_chunks = load_chunks(json.loads((ROOT_DIR / "data" / "seed.json").read_text()))
    retriever = HybridRetriever(seed_chunks, settings, embedder=None)
    doc = build_document(filename="press.txt", data=MANUAL.encode(), source_type="manual", language="en",
                         machine_id="HP-2", safety_critical=False)
    assert retriever.add_chunks(doc.chunks) == len(doc.chunks)
    assert retriever.add_chunks(doc.chunks) == 0  # adding the same chunks again changes nothing
    result = retriever.search("HP-2 accumulator precharge before restart", "HP-2")
    assert result.chunks and result.chunks[0]["chunk_id"].startswith("MAN-PRESS-")
    assert retriever.remove_chunks(lambda c: c.chunk_id.startswith(doc.doc_id + "-")) == len(doc.chunks)
    gone = retriever.search("HP-2 accumulator precharge before restart", "HP-2")
    assert all(not c["chunk_id"].startswith("MAN-PRESS-") for c in gone.chunks)


class _FlakyEmbedder:
    """Document embedding works; query embedding fails (a Gemini outage during a call)."""

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        raise RuntimeError("simulated outage")


def test_query_embedding_outage_falls_back_to_lexical_search_instead_of_failing():
    seed = json.loads((ROOT_DIR / "data" / "seed.json").read_text())
    retriever = HybridRetriever(load_chunks(seed), make_settings(), embedder=_FlakyEmbedder())
    result = retriever.search("M-14 se awaaz aa rahi hai, SOP kya bolta hai", "M-14")
    assert result.status in ("found", "weak")
    assert result.chunks[0]["chunk_id"] == "SOP-M14-004"


# ---------------------------------------------------------------- HTTP API
@pytest.fixture()
def admin(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "t0ken")
    return {"X-Admin-Token": "t0ken"}


def make_client(tmp_path, **overrides):
    settings = dataclasses.replace(make_settings(), database_path=str(tmp_path / "agent.db"), **overrides)
    return TestClient(create_app(settings))


def test_upload_is_hidden_without_the_admin_token(tmp_path, monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    client = make_client(tmp_path)
    files = {"file": ("press.txt", MANUAL.encode(), "text/plain")}
    assert client.post("/api/knowledge/documents", files=files).status_code == 404
    assert client.get("/api/knowledge/documents").status_code == 404


def test_upload_is_stored_searchable_and_listed(tmp_path, admin):
    client = make_client(tmp_path)
    files = {"file": ("press.pdf", make_pdf(MANUAL), "application/pdf")}
    created = client.post("/api/knowledge/documents", files=files, data={"machine_id": "HP-2"}, headers=admin)
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["chunks"] >= 1 and body["already_loaded"] is False
    assert client.post("/api/knowledge/documents", files=files, data={"machine_id": "HP-2"},
                       headers=admin).status_code == 200  # same file again: idempotent
    listed = client.get("/api/knowledge/documents", headers=admin).json()["documents"]
    assert [d["doc_id"] for d in listed] == [body["doc_id"]]
    assert client.get("/healthz").json()["knowledge_chunks"] > 19


def test_uploaded_knowledge_is_cited_in_a_text_answer(tmp_path, admin):
    client = make_client(tmp_path)
    client.post("/api/knowledge/documents", files={"file": ("press.txt", MANUAL.encode(), "text/plain")},
                data={"machine_id": "HP-2"}, headers=admin)
    with client.websocket_connect("/ws/session") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.receive_json()  # offline notice
        ws.send_json({"type": "text", "text": "HP-2 accumulator precharge kaise check karun"})
        events = []
        while True:
            event = ws.receive_json()
            events.append(event)
            if event["type"] == "turn_complete":
                break
    snippets = [e for e in events if e["type"] == "snippets"]
    assert snippets and any(c["chunk_id"].startswith("MAN-PRESS-") for c in snippets[0]["chunks"])


def test_uploads_survive_a_restart(tmp_path, admin):
    first = make_client(tmp_path)
    first.post("/api/knowledge/documents", files={"file": ("press.txt", MANUAL.encode(), "text/plain")},
               data={"machine_id": "HP-2"}, headers=admin)
    second = make_client(tmp_path)  # a new process reading the same database file
    listed = second.get("/api/knowledge/documents", headers=admin).json()["documents"]
    assert len(listed) == 1 and listed[0]["title"] == "press"


def test_delete_removes_the_document_from_the_index(tmp_path, admin):
    client = make_client(tmp_path)
    created = client.post("/api/knowledge/documents", files={"file": ("press.txt", MANUAL.encode(), "text/plain")},
                          headers=admin).json()
    assert client.delete(f"/api/knowledge/documents/{created['doc_id']}", headers=admin).status_code == 200
    assert client.delete(f"/api/knowledge/documents/{created['doc_id']}", headers=admin).status_code == 404
    assert client.delete("/api/knowledge/documents/SOP-M14-004", headers=admin).status_code == 404


def test_oversized_and_malformed_uploads_get_clear_status_codes(tmp_path, admin):
    client = make_client(tmp_path, max_upload_mb=1)
    too_big = b"a" * (1024 * 1024 + 10)
    response = client.post("/api/knowledge/documents", files={"file": ("big.txt", too_big, "text/plain")},
                           headers=admin)
    assert response.status_code == 413
    response = client.post("/api/knowledge/documents", files={"file": ("x.png", b"\x89PNG", "image/png")},
                           headers=admin)
    assert response.status_code == 422 and "Unsupported" in response.json()["detail"]
