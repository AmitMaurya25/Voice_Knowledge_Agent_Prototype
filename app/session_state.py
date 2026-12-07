"""State for one live call. Lives in memory for the call; anything that must survive
a reconnect (drafts, audit, handoffs) is written to SQLite by the action service.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field


@dataclass
class Utterance:
    start_ts: float
    text: str
    confidence: float | None


@dataclass
class SessionState:
    session_id: str
    user_id: str
    site_id: str
    language: str = "en"
    started_ts: float = field(default_factory=time.time)

    # User speech (finalized utterances only count for confirmation).
    utterances: list[Utterance] = field(default_factory=list)
    _partial: str = ""
    _partial_start: float | None = None
    _final_event: asyncio.Event = field(default_factory=asyncio.Event)

    # Read-back gate: a yes counts only if it starts after the read-back was delivered
    # and the model finished speaking that turn.
    delivered: dict[str, float] = field(default_factory=dict)  # payload_id -> delivered ts
    refusal_cursor: dict[str, float] = field(default_factory=dict)  # payload_id -> last refusal ts
    turn_complete_ts: list[float] = field(default_factory=list)

    # Per-turn citation allowlist (spec 9.1.3), reset after each turn's check.
    allowed_citations: set[str] = field(default_factory=set)
    allowed_machines: set[str] = field(default_factory=set)
    agent_text: list[str] = field(default_factory=list)

    # Counters for handoff rules (spec 9.4).
    none_count: int = 0
    low_conf_retries: int = 0
    machines_seen: set[str] = field(default_factory=set)  # for the episodic record, whole call

    # Tokens the model currently holds (the server never stores them in plaintext beyond this call).
    held_tokens: dict[str, str] = field(default_factory=dict)
    records: list[str] = field(default_factory=list)

    # ---- user speech -------------------------------------------------------
    def add_transcript_chunk(self, text: str, finished: bool) -> Utterance | None:
        if text:
            if not self._partial:
                self._partial_start = time.time()
            self._partial += text
        if finished:
            return self.finalize_user_speech()
        return None

    def add_typed_utterance(self, text: str) -> Utterance | None:
        self._partial = text
        self._partial_start = time.time()
        return self.finalize_user_speech(confidence=None)

    def finalize_user_speech(self, confidence: float | None = None) -> Utterance | None:
        text = self._partial.strip()
        start = self._partial_start or time.time()
        self._partial = ""
        self._partial_start = None
        if not text:
            return None
        utterance = Utterance(start, text, confidence)
        self.utterances.append(utterance)
        # A new user utterance starts a new grounding scope. Citations granted by
        # earlier tool results no longer cover what the agent says next.
        self.allowed_citations.clear()
        self.allowed_machines.clear()
        self._final_event.set()
        return utterance

    @property
    def has_open_utterance(self) -> bool:
        return bool(self._partial)

    async def wait_for_final_transcript(self, timeout: float) -> None:
        if not self._partial:
            return
        self._final_event.clear()
        try:
            await asyncio.wait_for(self._final_event.wait(), timeout)
        except TimeoutError:
            pass

    def speech_after(self, gate_ts: float) -> tuple[str, float | None]:
        """Concatenated finalized user speech that started after `gate_ts`, plus its confidence."""
        parts = [u for u in self.utterances if u.start_ts > gate_ts]
        if not parts:
            return "", None
        return " ".join(u.text for u in parts), parts[-1].confidence

    def last_confidence(self) -> float | None:
        return self.utterances[-1].confidence if self.utterances else None

    # ---- read-back gate ----------------------------------------------------
    def mark_delivered(self, payload_id: str, ts: float | None = None) -> None:
        self.delivered[payload_id] = ts or time.time()

    def mark_turn_complete(self, ts: float | None = None) -> None:
        self.turn_complete_ts.append(ts or time.time())

    def readback_gate(self, payload_id: str) -> float | None:
        """First model turn that completed after the read-back for this draft was delivered."""
        delivered_at = self.delivered.get(payload_id)
        if delivered_at is None:
            return None
        return next((t for t in self.turn_complete_ts if t >= delivered_at), None)

    # ---- citations ---------------------------------------------------------
    def grant_citations(self, ids: set[str], machines: set[str]) -> None:
        self.allowed_citations |= ids
        self.allowed_machines |= machines
        self.machines_seen |= machines

    def take_turn_text(self) -> tuple[str, set[str], set[str]]:
        """Agent text produced since the last check, plus the current grounding allowlist."""
        text = " ".join(self.agent_text).strip()
        self.agent_text.clear()
        return text, set(self.allowed_citations), set(self.allowed_machines)
