"""SQLite persistence.

Implements the spec's section 13 schema with these additions (see HANDOVER.md):
  * drafts.created_ts / expires_ts / executed_ts  numeric epochs for ordering and expiry
  * drafts.status may be 'unknown' (backend outcome not confirmed; never auto-retried)
  * audit.detail          machine-readable reason for every attempt
  * user_facts / procedures tables for semantic and procedural memory
  * knowledge_chunks      text uploaded by an operator (PDF, TXT, MD), reloaded at startup
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
  id TEXT PRIMARY KEY, session_id TEXT NOT NULL, user_id TEXT NOT NULL,
  site_id TEXT NOT NULL, machine_id TEXT, summary TEXT NOT NULL,
  outcome TEXT, ticket_id TEXT, language TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS drafts (
  payload_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, user_id TEXT NOT NULL,
  action_type TEXT NOT NULL, args_json TEXT NOT NULL, read_back TEXT NOT NULL,
  token_hash TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN
    ('pending','executing','unknown','executed','cancelled','expired','undone')),
  record_id TEXT, created_at TEXT NOT NULL, expires_at TEXT NOT NULL,
  created_ts REAL NOT NULL, expires_ts REAL NOT NULL, executed_ts REAL
);
CREATE INDEX IF NOT EXISTS ix_drafts_session_status ON drafts(session_id, status);
CREATE INDEX IF NOT EXISTS ix_drafts_record ON drafts(record_id);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, payload_id TEXT NOT NULL,
  action_type TEXT NOT NULL, user_id TEXT NOT NULL, session_id TEXT NOT NULL,
  result TEXT NOT NULL, record_id TEXT, detail TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS handoffs (
  id TEXT PRIMARY KEY, session_id TEXT NOT NULL, user_id TEXT NOT NULL,
  machine_id TEXT, reason TEXT NOT NULL, urgency TEXT NOT NULL,
  summary TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS user_facts (
  scope TEXT NOT NULL, fact_key TEXT NOT NULL, fact_value TEXT NOT NULL,
  updated_at TEXT NOT NULL, PRIMARY KEY (scope, fact_key)
);
CREATE TABLE IF NOT EXISTS procedures (
  name TEXT PRIMARY KEY, steps_json TEXT NOT NULL,
  successes INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS knowledge_chunks (
  chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, doc_name TEXT NOT NULL,
  source_type TEXT NOT NULL, title TEXT NOT NULL, text TEXT NOT NULL,
  machine_id TEXT, language TEXT NOT NULL, date TEXT NOT NULL,
  safety_critical INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_knowledge_doc ON knowledge_chunks(doc_id);
"""


def utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


class Database:
    """One connection guarded by a lock. Write paths run inside BEGIN IMMEDIATE transactions."""

    def __init__(self, path: str):
        self._lock = threading.RLock()
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        if path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def one(self, sql: str, params: tuple = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            return dict(row) if row else None

    def all(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
