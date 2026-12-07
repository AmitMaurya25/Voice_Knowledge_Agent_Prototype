"""Shared harness for tests and the evaluation runner. Everything is isolated per call."""

from __future__ import annotations

import asyncio
import dataclasses
import uuid
from pathlib import Path

import httpx
from fastapi import FastAPI

from app.actions import ActionService
from app.backend_client import BackendClient
from app.config import ROOT_DIR, Settings, load_settings
from app.db import Database
from app.memory import MemoryStore
from app.mock_backend import MockStore, build_mock_router, load_seed
from app.session_state import SessionState

SEED_PATH = ROOT_DIR / "data" / "seed.json"


def make_settings(**overrides) -> Settings:
    base = dataclasses.replace(
        load_settings(),
        app_env="test",
        database_path=":memory:",
        gemini_api_key="",
        groq_api_key="",  # tests never reach a real provider; a developer's .env must not switch modes
        model_provider="auto",
        allow_text_input=True,
        seed_path=str(SEED_PATH),
        mock_backend_url="",
        transcript_wait_ms=50,
        backend_timeout_seconds=2.0,
    )
    return dataclasses.replace(base, **overrides)


@dataclasses.dataclass
class Harness:
    settings: Settings
    db: Database
    store: MockStore
    backend: BackendClient
    memory: MemoryStore
    actions: ActionService

    def fault_count(self) -> int:
        return sum(1 for r in self.store.records.values() if r["kind"] == "fault")

    def audit(self) -> list[dict]:
        return self.db.all("SELECT result, detail, record_id, action_type FROM audit ORDER BY id")

    def draft_status(self, payload_id: str) -> str | None:
        row = self.db.one("SELECT status FROM drafts WHERE payload_id = ?", (payload_id,))
        return row["status"] if row else None


def build_harness(settings: Settings | None = None, backend_cls: type[BackendClient] = BackendClient) -> Harness:
    settings = settings or make_settings()
    seed = load_seed(settings.seed_path)
    db = Database(":memory:")
    store = MockStore(seed)
    mock_app = FastAPI()
    mock_app.include_router(build_mock_router(store))
    backend = backend_cls("http://mock-backend", settings.backend_timeout_seconds,
                          transport=httpx.ASGITransport(app=mock_app))
    memory = MemoryStore(db)
    actions = ActionService(db=db, backend=backend, memory=memory, settings=settings)
    return Harness(settings, db, store, backend, memory, actions)


def new_session(language: str = "hinglish") -> SessionState:
    return SessionState(session_id=uuid.uuid4().hex, user_id="EMP-2231",
                        site_id="SITE-PUNE-01", language=language)


async def read_back_delivered(session: SessionState, payload_id: str) -> None:
    """Simulate: the tool result reached the model, and the model finished speaking the read-back."""
    session.mark_delivered(payload_id)
    await asyncio.sleep(0.01)
    session.mark_turn_complete()


async def user_says(session: SessionState, text: str) -> None:
    await asyncio.sleep(0.01)  # later than the gate, so this speech counts
    session.add_typed_utterance(text)


SEED_FAULT_ID = "FLT-20388"
