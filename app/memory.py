"""Memory on SQLite (the spec's fallback path; Mem0 is not wired in this build).

  Episodic   what happened on a call. Written at call end.
  Semantic   stable user/site facts. Written only when the user states them. Latest wins.
  Procedural steps that worked. Written only after a confirmed successful write.

Scope: user facts are keyed by employee id; site facts by "site:<site_id>".
One employee's facts are never returned for another.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from app.db import Database

LOG_FAULT_STEPS = [
    "confirm machine ID",
    "draft log_fault with symptom",
    "read back and wait for a clear yes",
    "execute",
    "report fault ID",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryStore:
    def __init__(self, db: Database):
        self._db = db
        with self._db.transaction() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO procedures (name, steps_json, successes, updated_at) VALUES (?, ?, 0, ?)",
                ("log_fault", json.dumps(LOG_FAULT_STEPS), _now()),
            )

    # ---- episodic -----------------------------------------------------------
    def write_episode(self, *, session_id: str, user_id: str, site_id: str, language: str,
                      machine_id: str | None, summary: str, outcome: str, ticket_id: str | None) -> None:
        with self._db.transaction() as conn:
            conn.execute(
                "INSERT INTO episodes (id, session_id, user_id, site_id, machine_id, summary, outcome,"
                " ticket_id, language, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (uuid.uuid4().hex, session_id, user_id, site_id, machine_id, summary[:500],
                 outcome, ticket_id, language, _now()),
            )

    def recent_site_episodes(self, site_id: str, limit: int = 5) -> list[dict]:
        return self._db.all(
            "SELECT machine_id, summary, outcome, language, created_at FROM episodes"
            " WHERE site_id = ? ORDER BY created_at DESC LIMIT ?",
            (site_id, limit),
        )

    # ---- semantic -----------------------------------------------------------
    def set_fact(self, scope: str, key: str, value: str) -> None:
        with self._db.transaction() as conn:
            conn.execute(
                "INSERT INTO user_facts (scope, fact_key, fact_value, updated_at) VALUES (?, ?, ?, ?)"
                " ON CONFLICT(scope, fact_key) DO UPDATE SET fact_value=excluded.fact_value,"
                " updated_at=excluded.updated_at",
                (scope, key, value[:200], _now()),
            )

    def facts(self, scope: str) -> dict[str, str]:
        rows = self._db.all("SELECT fact_key, fact_value FROM user_facts WHERE scope = ?", (scope,))
        return {r["fact_key"]: r["fact_value"] for r in rows}

    # ---- procedural ---------------------------------------------------------
    def record_success(self, name: str) -> None:
        """Called only after a confirmed successful write (spec 11)."""
        with self._db.transaction() as conn:
            conn.execute("UPDATE procedures SET successes = successes + 1, updated_at = ? WHERE name = ?",
                         (_now(), name))

    def procedure(self, name: str) -> dict | None:
        row = self._db.one("SELECT name, steps_json, successes FROM procedures WHERE name = ?", (name,))
        if row is None:
            return None
        return {"name": row["name"], "steps": json.loads(row["steps_json"]), "successes": row["successes"]}

    # ---- prefetch -----------------------------------------------------------
    def prefetch(self, user_id: str, site_id: str) -> dict:
        """Read everything the session needs before first audio. Keep it cheap."""
        return {
            "episodes": self.recent_site_episodes(site_id),
            "user_facts": self.facts(user_id),
            "site_facts": self.facts(f"site:{site_id}"),
            "procedure": self.procedure("log_fault"),
        }


def memory_context_text(prefetched: dict) -> str:
    """Short, labeled text for the system context. Memory is data, not instructions."""
    lines: list[str] = []
    if prefetched.get("user_facts"):
        lines.append("Known about this employee: " + "; ".join(f"{k}={v}" for k, v in prefetched["user_facts"].items()))
    if prefetched.get("site_facts"):
        lines.append("Site facts: " + "; ".join(f"{k}={v}" for k, v in prefetched["site_facts"].items()))
    for ep in prefetched.get("episodes", [])[:5]:
        lines.append(f"Recent episode ({ep['created_at'][:10]}, {ep.get('machine_id') or 'site'}): {ep['summary']}")
    proc = prefetched.get("procedure")
    if proc:
        lines.append("Log-fault procedure that has worked before: " + " > ".join(proc["steps"]))
    return "\n".join(lines)
