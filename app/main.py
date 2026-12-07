"""Application factory.

Run:   uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
Keys are read on the server only (from the environment or a .env file in the project root).
The browser never receives GEMINI_API_KEY or GROQ_API_KEY.

Modes reported to the screen:
  live     GEMINI_API_KEY set (or MODEL_PROVIDER=gemini): live voice and text, Gemini Live model.
  text     GROQ_API_KEY set (and no Gemini key, or MODEL_PROVIDER=groq): text only, Groq writes answers.
  offline  no key: text only, template answers.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.actions import ActionService
from app.answers import AnswerWriter, GroqAnswerWriter
from app.backend_client import BackendClient
from app.config import ROOT_DIR, Settings, load_dotenv_file, load_settings
from app.db import Database
from app.guards import LANGUAGES
from app.knowledge import (DOC_ID_RE, KnowledgeError, build_document, delete_document, list_documents,
                           load_stored_chunks, save_document)
from app.live_session import LiveBridge, prefetch_memory
from app import live_session
from dataclasses import replace
import secrets
from app.memory import MemoryStore
from app.metrics import Metrics
from app.mock_backend import MockStore, build_mock_router, load_seed
from app.offline_driver import OfflineDriver
from app.retrieval import GeminiEmbedder, HybridRetriever, load_chunks
from app.session_state import SessionState
from app.tools import ToolRouter

log = logging.getLogger("voice_agent")
WEB_DIR = ROOT_DIR / "web"
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self' ws: wss:; media-src 'self' blob:; worker-src 'self' blob:; "
    "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
)


def _mode(settings: Settings) -> str:
    return {"gemini": "live", "groq": "text"}.get(settings.provider, "offline")


def _model_name(settings: Settings) -> str | None:
    return {"gemini": settings.gemini_live_model, "groq": settings.groq_model}.get(settings.provider)


def _require_admin(expected_env: str | None, token: str | None) -> None:
    """Admin routes are disabled unless ADMIN_TOKEN is set. A wrong token looks the same as disabled."""
    if not expected_env or not token or not hmac.compare_digest(token, expected_env):
        raise HTTPException(status_code=404)


def _origin_ok(websocket: WebSocket, settings: Settings) -> bool:
    origin = websocket.headers.get("origin")
    if origin is None:  # non-browser client; network access control still applies
        return True
    if settings.allowed_origins:
        return origin in settings.allowed_origins
    return urlparse(origin).netloc == websocket.headers.get("host", "")


def _write_episode(memory: MemoryStore, session: SessionState) -> None:
    if not session.utterances and not session.records:
        return
    machines = ", ".join(sorted(session.machines_seen)) or "none"
    records = ", ".join(session.records) or "none"
    memory.write_episode(
        session_id=session.session_id, user_id=session.user_id, site_id=session.site_id,
        language=session.language, machine_id=next(iter(sorted(session.machines_seen)), None),
        summary=f"Machines discussed: {machines}. Records: {records}. User turns: {len(session.utterances)}.",
        outcome="resolved" if session.records else "open",
        ticket_id=next((r for r in session.records if r.startswith("TKT")), None),
    )


def create_app(settings: Settings | None = None, *, backend_transport: httpx.AsyncBaseTransport | None = None,
               embedder=None, answer_writer: AnswerWriter | None = None) -> FastAPI:
    if settings is None:
        load_dotenv_file()  # reads ROOT_DIR/.env; real environment variables win
        settings = load_settings()
    logging.basicConfig(level=logging.INFO if settings.app_env != "test" else logging.WARNING)
    seed = load_seed(settings.seed_path)
    db = Database(settings.database_path)
    store = MockStore(seed)
    mock_router = build_mock_router(store)

    if settings.mock_backend_url:
        base_url, transport = settings.mock_backend_url, backend_transport
    else:  # in-process mock backend: same HTTP contract, no network hop
        mock_app = FastAPI()
        mock_app.include_router(mock_router)
        base_url, transport = "http://mock-backend", backend_transport or httpx.ASGITransport(app=mock_app)
    backend = BackendClient(base_url, settings.backend_timeout_seconds, transport=transport)

    memory = MemoryStore(db)
    # Embeddings come from Gemini whenever its key is set, even in Groq text mode. Groq has no embedding model here.
    if embedder is None and settings.gemini_api_key:
        try:
            embedder = GeminiEmbedder(settings.gemini_api_key, settings.embedding_model, settings.cache_dir)
        except Exception:  # retrieval degrades to lexical-only; the demo must not depend on one API
            log.exception("embedder unavailable; lexical retrieval only")
    seed_chunks = load_chunks(seed)
    known = {c.chunk_id for c in seed_chunks}
    stored = [c for c in load_stored_chunks(db) if c.chunk_id not in known]  # documents uploaded earlier
    retriever = HybridRetriever(seed_chunks + stored, settings, embedder)

    if answer_writer is None and settings.groq_api_key:
        answer_writer = GroqAnswerWriter(api_key=settings.groq_api_key, model=settings.groq_model,
                                         base_url=settings.groq_base_url,
                                         timeout_seconds=settings.groq_timeout_seconds)
    metrics = Metrics()
    actions = ActionService(db=db, backend=backend, memory=memory, settings=settings)
    router = ToolRouter(settings=settings, retriever=retriever, actions=actions, metrics=metrics)
    demo = seed["demo_user"]
    site_id = seed["site_id"]
    machine_ids = sorted(store.machines)

    configured_provider = settings.provider
    provider_status = {"configured": configured_provider, "state": "unchecked"}
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        nonlocal settings
        if settings.app_env != "test":
            if settings.provider == "gemini":
                try:
                    await asyncio.wait_for(live_session.probe_live(settings), 12)
                    provider_status["state"] = "connected"
                except Exception as exc:
                    provider_status["gemini_error"] = type(exc).__name__
                    settings = replace(settings, model_provider="groq", allow_text_input=True)
            if settings.provider == "groq":
                try:
                    async with httpx.AsyncClient(timeout=8) as c:
                        r = await c.post(settings.groq_base_url + "/chat/completions", headers={"Authorization": "Bearer " + settings.groq_api_key}, json={"model": settings.groq_model, "messages": [{"role":"user","content":"Say OK"}], "max_completion_tokens": 32})
                        r.raise_for_status()
                    provider_status["state"] = "connected"
                except Exception as exc:
                    provider_status["groq_error"] = type(exc).__name__
                    settings = replace(settings, groq_api_key="", model_provider="groq", allow_text_input=True)
        if settings.provider == "offline":
            provider_status["state"] = "local"
        yield
        await backend.close()
        if isinstance(answer_writer, GroqAnswerWriter):
            await answer_writer.aclose()
        db.close()

    access_token = os.environ.get("APP_ACCESS_TOKEN", "")
    if settings.app_env == "production" and len(access_token) < 24:
        raise RuntimeError("Production requires APP_ACCESS_TOKEN of at least 24 characters")
    def authorized(headers):
        if not access_token:
            return True
        import base64
        try:
            scheme, value = headers.get("authorization", "").split(" ", 1)
            password = base64.b64decode(value, validate=True).decode().split(":", 1)[1]
            return scheme.lower() == "basic" and hmac.compare_digest(password, access_token)
        except Exception:
            return False
    app = FastAPI(title="Voice Knowledge & Decision Agent", version="1.0.0", lifespan=lifespan)
    if settings.app_env == "test":
        app.include_router(mock_router)

    @app.middleware("http")
    async def security_headers(request, call_next):
        if request.url.path != "/healthz" and not authorized(request.headers):
            return JSONResponse({"detail":"Authentication required"}, status_code=401, headers={"WWW-Authenticate": "Basic realm=VoiceAgent"})
        if settings.app_env != "test" and request.url.path.startswith("/v1/"):
            return JSONResponse({"detail": "Not found"}, status_code=404)
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", CSP)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "mode": _mode(settings), "provider": settings.provider,
                "provider_check": provider_status, "knowledge_chunks": len(retriever), "semantic_retrieval": retriever.semantic_enabled}

    @app.get("/api/metrics")
    def api_metrics(x_admin_token: str | None = Header(default=None)) -> dict:
        _require_admin(os.environ.get("ADMIN_TOKEN", ""), x_admin_token)
        return metrics.snapshot()

    @app.post("/api/knowledge/documents")
    async def upload_document(
        file: UploadFile = File(...),
        machine_id: str | None = Form(default=None),
        source_type: str = Form(default="manual"),
        language: str = Form(default="en"),
        safety_critical: bool = Form(default=False),
        x_admin_token: str | None = Header(default=None),
    ) -> JSONResponse:
        """Add a PDF, TXT or MD file to the knowledge base. Admin only. Stored in SQLite, so it survives restarts.

        Mark `safety_critical` only for steps that must trigger a supervisor handoff when read.
        """
        _require_admin(os.environ.get("ADMIN_TOKEN", ""), x_admin_token)
        limit = settings.max_upload_mb * 1024 * 1024
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(status_code=413, detail=f"File is larger than {settings.max_upload_mb} MB.")
        try:
            doc = await asyncio.to_thread(
                build_document, filename=file.filename or "upload", data=data, source_type=source_type,
                language=language, machine_id=machine_id or None, safety_critical=safety_critical)
        except KnowledgeError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        created = await asyncio.to_thread(save_document, db, doc)
        await asyncio.to_thread(retriever.add_chunks, doc.chunks)  # idempotent: already-indexed chunks are skipped
        body = {"doc_id": doc.doc_id, "title": doc.title, "chunks": len(doc.chunks),
                "already_loaded": not created, "semantic_retrieval": retriever.semantic_enabled}
        return JSONResponse(body, status_code=201 if created else 200)

    @app.get("/api/knowledge/documents")
    def list_knowledge(x_admin_token: str | None = Header(default=None)) -> dict:
        _require_admin(os.environ.get("ADMIN_TOKEN", ""), x_admin_token)
        return {"documents": list_documents(db)}

    @app.delete("/api/knowledge/documents/{doc_id}")
    def delete_knowledge(doc_id: str, x_admin_token: str | None = Header(default=None)) -> dict:
        """Remove an uploaded document from the database and the live index. Seeded knowledge cannot be removed here."""
        _require_admin(os.environ.get("ADMIN_TOKEN", ""), x_admin_token)
        if not DOC_ID_RE.match(doc_id):
            raise HTTPException(status_code=404)
        removed = delete_document(db, doc_id)
        if removed == 0:
            raise HTTPException(status_code=404)
        retriever.remove_chunks(lambda c: c.chunk_id.startswith(doc_id + "-"))
        return {"doc_id": doc_id, "chunks_removed": removed}

    @app.websocket("/ws/session")
    async def ws_session(websocket: WebSocket) -> None:
        if not authorized(websocket.headers) or not _origin_ok(websocket, settings):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        user_id = demo["user_id"] if settings.app_env == "test" else "session-" + secrets.token_hex(12)
        session = SessionState(session_id=uuid.uuid4().hex, user_id=user_id, site_id=site_id,
                               language=demo["language"])
        send_lock = asyncio.Lock()

        async def send_json(obj: dict) -> None:
            async with send_lock:
                await websocket.send_text(json.dumps(obj, ensure_ascii=False))

        async def send_bytes(data: bytes) -> None:
            async with send_lock:
                await websocket.send_bytes(data)

        memory_context = await prefetch_memory(memory, user_id, site_id,
                                               settings.memory_prefetch_timeout_ms)
        await send_json({
            "type": "ready", "session_id": session.session_id,
            "mode": _mode(settings), "provider": settings.provider, "model": _model_name(settings),
            "user": {"user_id": user_id, "name": demo["name"]}, "site_id": site_id,
            "language": session.language, "languages": sorted(LANGUAGES),
            "machines": machine_ids, "allow_text_input": settings.allow_text_input,
            "semantic_retrieval": retriever.semantic_enabled, "memory_loaded": bool(memory_context),
            "language_hints": list(settings.language_hints),
        })

        bridge: LiveBridge | None = None
        bridge_task: asyncio.Task | None = None
        driver: OfflineDriver | None = None
        if settings.voice_enabled:
            bridge = LiveBridge(settings=settings, session=session, router=router, memory=memory,
                                metrics=metrics, send_json=send_json, send_bytes=send_bytes,
                                vocabulary=machine_ids)
            async def run_bridge():
                nonlocal bridge, driver
                try:
                    await bridge.run(memory_context)
                finally:
                    if bridge is not None:
                        bridge.stop()
                    bridge = None
                driver = OfflineDriver(session=session, router=router, actions=actions, metrics=metrics,
                                       send_json=send_json, max_words=settings.confirm_max_words,
                                       min_confidence=settings.min_transcript_confidence, answers=answer_writer)
                await send_json({"type":"status", "state":"offline", "message":"Voice unavailable; use text."})
            bridge_task = asyncio.create_task(run_bridge())
        else:
            driver = OfflineDriver(session=session, router=router, actions=actions, metrics=metrics,
                                   send_json=send_json, max_words=settings.confirm_max_words,
                                   min_confidence=settings.min_transcript_confidence, answers=answer_writer)
            notice = ("Voice needs GEMINI_API_KEY on the server. Text answers are written by Groq." if settings.provider == "groq"
                      else "No model key set. Voice is off. Use the text panel.")
            await send_json({"type": "status", "state": "offline", "message": notice})

        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    if bridge is not None and len(message["bytes"]) <= 65536:
                        bridge.push_audio(message["bytes"])
                    continue
                if not message.get("text"):
                    continue
                try:
                    payload = json.loads(message["text"])
                except ValueError:
                    await send_json({"type": "notice", "level": "warning", "message": "Malformed message."})
                    continue
                if not isinstance(payload, dict):
                    continue
                kind = payload.get("type")
                if kind == "text":
                    if not settings.allow_text_input and not (configured_provider == "gemini" and driver is not None):
                        await send_json({"type": "notice", "level": "warning",
                                         "message": "Text input is disabled on this server."})
                    elif driver is not None:
                        await driver.handle(str(payload.get("text", ""))[:500])
                    elif bridge is not None:
                        session.add_typed_utterance(str(payload.get("text", ""))[:500])
                        await send_json({"type": "transcript", "role": "user",
                                         "text": payload.get("text", ""), "final": True})
                        await bridge.send_text(str(payload.get("text", ""))[:500])
                elif kind == "cancel_draft":
                    pid = str(payload.get("payload_id", ""))
                    if driver is not None:
                        await driver.cancel_draft(pid)
                    else:
                        for event in router.cancel_from_ui(session, pid):
                            await send_json(event)
                elif kind == "set_language":
                    lang = payload.get("language")
                    if lang in LANGUAGES:
                        session.language = lang
                        await asyncio.to_thread(memory.set_fact, user_id, "language", lang)
                        await send_json({"type": "status", "state": "language", "message": f"Language set to {lang}."})
                elif kind == "metric":
                    ms, mkind = payload.get("ms"), payload.get("kind")
                    if isinstance(ms, (int, float)) and 0 <= ms <= 60000 and mkind in ("filler", "answer"):
                        metrics.observe_ttfab(mkind, float(ms))
                elif kind == "ping":
                    await send_json({"type": "pong"})
        except WebSocketDisconnect:
            pass
        finally:
            if bridge is not None:
                bridge.stop()
            if bridge_task is not None:
                bridge_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await bridge_task
            with contextlib.suppress(Exception):
                await asyncio.to_thread(_write_episode, memory, session)

    return app
