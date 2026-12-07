"""Write-path service: draft -> read-back -> spoken yes -> execute, plus undo and handoff.

Every write is gated on the server (spec 9.2 and 9.3). The model never holds arguments
after drafting. It passes back payload_id and the token, and the server re-checks
the token, session, expiry, read-back gate, and the three confirmation layers.

Execute state machine (idempotent):
    pending -> executing -> executed
                       \\-> cancelled   (definitive backend rejection, or user said no)
                       \\-> unknown     (timeout or 5xx: outcome not confirmed; never auto-retried)
    unknown -> executed | cancelled     (reconciled by idempotency-key lookup, no re-POST)
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import time
import uuid
from typing import Any, Callable

from app.backend_client import BackendClient, BackendError, BackendRejected, BackendTimeout
from app.config import Settings
from app.db import Database, utc_iso
from app.guards import (
    ALLOWED_ACTIONS,
    URGENCIES,
    ValidationError,
    check_confirmation,
    clean_text,
    normalize_machine_id,
    tokens_match,
    token_hash,
    tokenize,
)
from app.memory import MemoryStore
from app.session_state import SessionState
from app.synonyms import STOPWORDS, canonical

log = logging.getLogger(__name__)
_RECORD_RE = re.compile(r"^(FLT|TKT)-\d{1,10}$")
_MACHINE_TOKEN_RE = re.compile(r"^[a-z]{1,3}-\d+$")

READBACK_LOG_FAULT = {
    "en": "Log a fault on {machine}, symptom: {symptom}. Shall I go ahead? Say yes to confirm.",
    "hinglish": "{machine} par fault log karna hai, symptom: {symptom}. Kar doon?",
    "hi": "{machine} पर फ़ॉल्ट लॉग करना है, symptom: {symptom}. कर दूँ?",
    "tanglish": "{machine}-ku fault log panna venuma? Symptom: {symptom}. Confirm panna 'haan' sollungal.",
    "ta": "{machine} இயந்திரத்தில் fault log செய்யவா? Symptom: {symptom}. உறுதிப்படுத்த 'ஆமா' என்று சொல்லுங்கள்.",
}
READBACK_TICKET = {
    "en": "Create a ticket: {title}. Shall I go ahead? Say yes to confirm.",
    "hinglish": "Ticket banana hai: {title}. Kar doon?",
}
DUPLICATE_NOTE = {
    "en": " Note: open fault {rid} already exists for this machine. Still log it?",
    "hinglish": " Dhyan dein: {rid} pehle se open hai. Phir bhi log karun?",
    "hi": " ध्यान दें: {rid} पहले से खुला है। फिर भी लॉग करूँ?",
    "tanglish": " Gavanikkavum: {rid} munnaadiye open-a irukku. Innum log panna venuma?",
    "ta": " கவனிக்க: {rid} ஏற்கனவே திறந்துள்ளது. இன்னும் பதிவு செய்யவா?",
}
UNDO_READBACK = {
    "en": "Cancel {rid}? Say yes to confirm.",
    "hinglish": "{rid} cancel karna hai? Haan bolo.",
    "hi": "{rid} रद्द करना है? हाँ बोलें।",
    "tanglish": "{rid}-ai cancel panna venuma? 'Haan' sollungal.",
    "ta": "{rid} ரத்து செய்யவா? 'ஆமா' என்று சொல்லுங்கள்.",
}
REFUSAL_HINT = {
    "no_affirmative": "No clear yes was heard. Ask the user once more for a short yes or no.",
    "too_long": "The reply was too long to count as a yes. Ask for a short yes or no.",
    "negation": "The user did not confirm, so the draft was discarded. Ask what they want to change, then redraft and read back. Do not execute.",
    "low_confidence": "The speech was unclear. Ask the user to repeat.",
    "empty_transcript": "Nothing was heard. Ask the user to repeat.",
    "readback_not_delivered": "Read the read-back to the user first, then wait for a yes.",
    "expired": "The draft expired. Redraft and read back again.",
    "cancelled_by_user": "Draft cancelled. Confirm the cancellation to the user.",
}


def _lang(session: SessionState, table: dict[str, str]) -> str:
    return table.get(session.language, table["en"])


def render_read_back(language: str, action_type: str, args: dict, duplicate: dict | None) -> str:
    if action_type == "log_fault":
        table = READBACK_LOG_FAULT
        text = table.get(language, table["en"]).format(machine=args["machine_id"], symptom=args["symptom"])
    else:
        table = READBACK_TICKET
        text = table.get(language, table["en"]).format(title=args["title"])
    if duplicate:
        text += DUPLICATE_NOTE.get(language, DUPLICATE_NOTE["en"]).format(rid=duplicate["record_id"])
    return text


def _content_terms(text: str) -> set[str]:
    return {
        canonical(t) for t in tokenize(text)
        if t not in STOPWORDS and len(t) > 2 and not _MACHINE_TOKEN_RE.match(t)
    }


def find_duplicate(symptom: str, open_faults: list[dict]) -> dict | None:
    """Open fault on the same machine with an overlapping symptom (overlap coefficient >= 0.5)."""
    wanted = _content_terms(symptom)
    if not wanted:
        return None
    for fault in open_faults:
        have = _content_terms(fault.get("symptom", ""))
        shared = wanted & have
        if shared and len(shared) / min(len(wanted), len(have) or 1) >= 0.5:
            return {"record_id": fault["fault_id"], "symptom": fault.get("symptom", "")}
    return None


class ActionService:
    def __init__(self, *, db: Database, backend: BackendClient, memory: MemoryStore,
                 settings: Settings, clock: Callable[[], float] = time.time):
        self._db = db
        self._backend = backend
        self._memory = memory
        self._s = settings
        self._clock = clock

    # ------------------------------------------------------------------ helpers
    def _audit(self, conn, *, payload_id: str, action_type: str, session: SessionState,
               result: str, record_id: str | None = None, detail: str | None = None) -> None:
        conn.execute(
            "INSERT INTO audit (payload_id, action_type, user_id, session_id, result, record_id, detail, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (payload_id or "", action_type, session.user_id, session.session_id, result,
             record_id, detail, utc_iso(self._clock())),
        )

    def _refuse(self, session: SessionState, payload_id: str, action_type: str, detail: str, message: str) -> dict:
        """Confirmation-gate refusal: `refused` + `reason`. The model should ask again or stop."""
        with self._db.transaction() as conn:
            self._audit(conn, payload_id=payload_id, action_type=action_type, session=session,
                        result="refused", detail=detail)
        return {"ok": False, "refused": True, "reason": detail, "message": message}

    def _reject(self, session: SessionState, action_type: str, error: str, message: str) -> dict:
        """Validation or lookup error: `error` + `message`. Nothing was drafted or written."""
        with self._db.transaction() as conn:
            self._audit(conn, payload_id="", action_type=action_type, session=session,
                        result="refused", detail=error)
        return {"ok": False, "error": error, "message": message}

    def _load(self, payload_id: str) -> dict | None:
        return self._db.one("SELECT * FROM drafts WHERE payload_id = ?", (payload_id,))

    def _finish(self, session: SessionState, draft: dict, status: str, *, result: str,
                record_id: str | None = None, executed_ts: float | None = None, detail: str | None = None) -> None:
        with self._db.transaction() as conn:
            conn.execute(
                "UPDATE drafts SET status = ?, record_id = COALESCE(?, record_id),"
                " executed_ts = COALESCE(?, executed_ts) WHERE payload_id = ?",
                (status, record_id, executed_ts, draft["payload_id"]),
            )
            self._audit(conn, payload_id=draft["payload_id"], action_type=draft["action_type"],
                        session=session, result=result, record_id=record_id, detail=detail)

    def _validate(self, session: SessionState, action_type: str, args: dict) -> dict:
        if action_type == "log_fault":
            return {
                "machine_id": normalize_machine_id(args.get("machine_id")),
                "symptom": clean_text(args.get("symptom"), 200, "symptom", min_len=3),
                "reported_by": session.user_id,
                "observed_at": utc_iso(self._clock()),
            }
        machine = normalize_machine_id(args["machine_id"]) if args.get("machine_id") else None
        return {
            "machine_id": machine,
            "title": clean_text(args.get("title"), 120, "title", min_len=3),
            "description": clean_text(args["description"], 1000, "description") if args.get("description") else "",
            "reported_by": session.user_id,
        }

    async def _yes_check(self, session: SessionState, draft: dict) -> tuple[str | None, bool]:
        """Returns (refusal reason or None when confirmed, cancel_requested)."""
        if self._clock() > draft["expires_ts"]:
            return "expired", False
        gate = session.readback_gate(draft["payload_id"])
        if gate is None:
            return "readback_not_delivered", False
        # Speech before the last refusal has already been judged; only later speech counts.
        gate = max(gate, session.refusal_cursor.get(draft["payload_id"], gate))
        await session.wait_for_final_transcript(self._s.transcript_wait_ms / 1000)
        if session.has_open_utterance:
            return "unfinished_transcript", False
        speech, confidence = session.speech_after(gate)
        result = check_confirmation(
            speech, confidence,
            max_words=self._s.confirm_max_words, min_confidence=self._s.min_transcript_confidence,
        )
        if result.ok:
            return None, False
        return result.reason, result.cancel_requested

    def _yes_refusal(self, session: SessionState, draft: dict, reason: str, cancel: bool) -> dict:
        if reason == "expired":
            self._finish(session, draft, "expired", result="refused", detail="expired")
        elif cancel:
            self._finish(session, draft, "cancelled", result="refused", detail="cancelled_by_user")
            reason = "cancelled_by_user"
        elif reason == "negation":
            # Spec 8.7 and 18: a hesitation or correction discards the draft; the user must redraft.
            self._finish(session, draft, "cancelled", result="refused", detail="negation_discard")
        else:
            if reason in ("low_confidence", "empty_transcript"):
                session.low_conf_retries += 1
            session.refusal_cursor[draft["payload_id"]] = self._clock()
            with self._db.transaction() as conn:
                self._audit(conn, payload_id=draft["payload_id"], action_type=draft["action_type"],
                            session=session, result="refused", detail=reason)
        return {
            "ok": False, "refused": True, "reason": reason,
            "message": REFUSAL_HINT.get(reason, "Ask the user to confirm again."),
            "draft_ended": reason in ("negation", "cancelled_by_user", "expired"),
            "suggest_handoff": session.low_conf_retries >= 2,
        }

    def _claim(self, payload_id: str) -> bool:
        """Atomic pending -> executing. Returns False if another call already claimed it."""
        with self._db.transaction() as conn:
            cur = conn.execute("UPDATE drafts SET status = 'executing' WHERE payload_id = ? AND status = 'pending'",
                               (payload_id,))
            return cur.rowcount == 1

    # ------------------------------------------------------------------ draft
    async def draft_action(self, session: SessionState, action_type: str, args: dict | None) -> dict:
        args = args or {}
        if action_type not in ALLOWED_ACTIONS:
            return self._reject(session, str(action_type)[:40], "unsupported_action",
                                "Only log_fault and create_ticket are supported.")
        try:
            clean = self._validate(session, action_type, args)
        except ValidationError as exc:
            return self._reject(session, action_type, "invalid_args", str(exc))

        machine_id = clean.get("machine_id")
        if machine_id:
            try:
                machine = await self._backend.get_machine(machine_id)
            except BackendError:
                return {"ok": False, "error": "backend_unavailable",
                        "message": "Cannot verify the machine right now. Do not draft. Tell the user and offer to try again."}
            if machine is None:
                return {"ok": False, "error": "unknown_machine", "ask_user": True,
                        "message": f"{machine_id} is not a known machine. Ask the user once to confirm the machine ID. Do not draft."}
            session.allowed_machines.add(machine_id)
            session.machines_seen.add(machine_id)

        duplicate = None
        if action_type == "log_fault":
            try:
                open_faults = await self._backend.list_open_faults(machine_id)
            except BackendError:
                return {"ok": False, "error": "backend_unavailable",
                        "message": "Cannot run the duplicate check right now. Do not draft."}
            duplicate = find_duplicate(clean["symptom"], open_faults)
            if duplicate:
                # The duplicate record came from a backend lookup in this turn, so it is grounded.
                session.allowed_citations.add(duplicate["record_id"])

        payload_id = uuid.uuid4().hex
        token = secrets.token_urlsafe(24)
        now = self._clock()
        expires = now + self._s.draft_ttl_seconds
        read_back = render_read_back(session.language, action_type, clean, duplicate)
        with self._db.transaction() as conn:
            conn.execute("UPDATE drafts SET status = 'cancelled' WHERE session_id = ? AND status = 'pending'",
                         (session.session_id,))  # a redraft discards any earlier pending draft
            conn.execute(
                "INSERT INTO drafts (payload_id, session_id, user_id, action_type, args_json, read_back,"
                " token_hash, status, created_at, expires_at, created_ts, expires_ts)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                (payload_id, session.session_id, session.user_id, action_type, json.dumps(clean),
                 read_back, token_hash(token), utc_iso(now), utc_iso(expires), now, expires),
            )
            self._audit(conn, payload_id=payload_id, action_type=action_type, session=session,
                        result="drafted", detail=f"duplicate={duplicate['record_id']}" if duplicate else None)
        session.held_tokens[payload_id] = token
        card = {
            "action_type": action_type,
            "machine_id": machine_id,
            "symptom": clean.get("symptom"),
            "title": clean.get("title"),
            "reported_by": session.user_id,
            "status": "awaiting_yes",
            "duplicate": duplicate,
            "expires_in_seconds": self._s.draft_ttl_seconds,
        }
        return {
            "ok": True, "payload_id": payload_id, "confirmation_token": token,
            "read_back_text": read_back, "dry_run_card": card, "duplicate": duplicate,
            "expires_in_seconds": self._s.draft_ttl_seconds,
            "instructions": "Read read_back_text aloud exactly. Wait for the user's spoken yes before calling execute_action.",
        }

    # ------------------------------------------------------------------ execute
    async def execute_action(self, session: SessionState, payload_id: str, confirmation_token: str) -> dict:
        draft = self._load(payload_id) if payload_id else None
        if draft is None:
            return self._refuse(session, payload_id or "", "unknown", "unknown_payload",
                                "No such draft. Redraft and read back again.")
        if draft["session_id"] != session.session_id:
            return self._refuse(session, payload_id, draft["action_type"], "session_mismatch",
                                "That draft does not belong to this call.")
        if not isinstance(confirmation_token, str) or not tokens_match(confirmation_token, draft["token_hash"]):
            return self._refuse(session, payload_id, draft["action_type"], "bad_token",
                                "Confirmation token does not match. Do not execute.")

        status = draft["status"]
        if status == "executed":
            with self._db.transaction() as conn:
                self._audit(conn, payload_id=payload_id, action_type=draft["action_type"], session=session,
                            result="refused", record_id=draft["record_id"], detail="already_executed")
            return {"ok": True, "status": "executed", "record_id": draft["record_id"], "idempotent": True,
                    "message": f"{draft['record_id']} was already logged. No new write."}
        if status == "executing":
            return {"ok": False, "status": "in_progress",
                    "message": "The previous write is still being processed. Do not claim success yet."}
        if status == "unknown":
            return await self._reconcile(session, draft)
        if status != "pending":
            return self._refuse(session, payload_id, draft["action_type"], f"draft_{status}",
                                "This draft is no longer active. Redraft and read back again.")

        reason, cancel = await self._yes_check(session, draft)
        if reason is not None:
            return self._yes_refusal(session, draft, reason, cancel)

        if not self._claim(payload_id):
            return {"ok": False, "status": "in_progress", "message": "Already being processed."}
        args = json.loads(draft["args_json"])
        try:
            if draft["action_type"] == "log_fault":
                body = {"machine_id": args["machine_id"], "symptom": args["symptom"],
                        "reported_by": args["reported_by"], "observed_at": args["observed_at"]}
                response = await self._backend.create_fault(body, idempotency_key=payload_id)
                record_id = response["fault_id"]
            else:
                body = {"machine_id": args.get("machine_id"), "title": args["title"],
                        "description": args.get("description", ""), "reported_by": args["reported_by"]}
                response = await self._backend.create_ticket(body, idempotency_key=payload_id)
                record_id = response["ticket_id"]
        except BackendTimeout:
            return self._unknown(session, draft, "timeout")
        except BackendRejected as exc:
            self._finish(session, draft, "cancelled", result="failed", detail=f"rejected: {exc}"[:200])
            return {"ok": False, "status": "failed",
                    "message": "The backend rejected the write. Nothing was logged. Tell the user and offer to redraft."}
        except (BackendError, KeyError, TypeError):
            return self._unknown(session, draft, "backend_error")

        executed_ts = self._clock()
        self._finish(session, draft, "executed", result="executed", record_id=record_id, executed_ts=executed_ts)
        session.records.append(record_id)
        session.allowed_citations.add(record_id)
        session.low_conf_retries = 0
        if draft["action_type"] == "log_fault":
            await asyncio.to_thread(self._memory.record_success, "log_fault")  # procedural memory: confirmed success only
        return {"ok": True, "status": "executed", "record_id": record_id,
                "message": f"{record_id} logged for {args.get('machine_id') or 'the site'}."}

    def _unknown(self, session: SessionState, draft: dict, reason: str) -> dict:
        self._finish(session, draft, "unknown", result="failed", detail=f"unknown_outcome:{reason}")
        return {"ok": False, "status": "unknown",
                "message": "The write was not confirmed. Do not retry and never say it was logged. Tell the user you are checking, then call execute_action again later."}

    async def _reconcile(self, session: SessionState, draft: dict) -> dict:
        """Check whether the earlier write landed, by idempotency key. Never re-POSTs."""
        try:
            found = await self._backend.find_by_idempotency_key(draft["payload_id"])
        except BackendError:
            return {"ok": False, "status": "unknown",
                    "message": "Still cannot confirm the earlier write. Tell the user honestly. Do not retry."}
        if found is not None:
            record_id = found["record_id"]
            self._finish(session, draft, "executed", result="executed", record_id=record_id,
                         executed_ts=self._clock(), detail="reconciled")
            session.records.append(record_id)
            session.allowed_citations.add(record_id)
            return {"ok": True, "status": "executed", "record_id": record_id, "reconciled": True,
                    "message": f"Confirmed: {record_id} was logged."}
        self._finish(session, draft, "cancelled", result="failed", detail="not_written_confirmed")
        return {"ok": False, "status": "failed",
                "message": "Confirmed that nothing was written. Redraft and read back before asking for a yes."}

    # ------------------------------------------------------------------ undo
    async def undo_action(self, session: SessionState, record_id: str,
                          payload_id: str | None = None, confirmation_token: str | None = None) -> dict:
        if not isinstance(record_id, str) or not _RECORD_RE.match(record_id.strip().upper()):
            return {"ok": False, "error": "invalid_args", "message": "record_id must look like FLT-20417."}
        record_id = record_id.strip().upper()
        if not payload_id:
            return self._undo_prepare(session, record_id)
        return await self._undo_execute(session, record_id, payload_id, confirmation_token or "")

    def _undo_prepare(self, session: SessionState, record_id: str) -> dict:
        original = self._db.one(
            "SELECT * FROM drafts WHERE session_id = ? AND record_id = ? AND status = 'executed'"
            " ORDER BY executed_ts DESC LIMIT 1", (session.session_id, record_id))
        if original is None:
            return {"ok": False, "error": "not_found", "message": "No action in this call matches that record ID."}
        if self._clock() - (original["executed_ts"] or 0) > self._s.undo_window_seconds:
            with self._db.transaction() as conn:
                self._audit(conn, payload_id=original["payload_id"], action_type=original["action_type"],
                            session=session, result="refused", detail="undo_window_expired")
            return {"ok": False, "error": "undo_window_expired", "offer_handoff": True,
                    "message": "The undo window has passed. Offer a handoff to a supervisor instead."}
        now = self._clock()
        payload = uuid.uuid4().hex
        token = secrets.token_urlsafe(24)
        read_back = UNDO_READBACK.get(session.language, UNDO_READBACK["en"]).format(rid=record_id)
        args = {"record_id": record_id, "original_payload_id": original["payload_id"]}
        with self._db.transaction() as conn:
            conn.execute(
                "INSERT INTO drafts (payload_id, session_id, user_id, action_type, args_json, read_back,"
                " token_hash, status, created_at, expires_at, created_ts, expires_ts)"
                " VALUES (?, ?, ?, 'undo', ?, ?, ?, 'pending', ?, ?, ?, ?)",
                (payload, session.session_id, session.user_id, json.dumps(args), read_back, token_hash(token),
                 utc_iso(now), utc_iso(now + self._s.draft_ttl_seconds), now, now + self._s.draft_ttl_seconds),
            )
            self._audit(conn, payload_id=payload, action_type="undo", session=session, result="drafted",
                        record_id=record_id)
        session.held_tokens[payload] = token
        return {
            "ok": True, "phase": "confirm", "payload_id": payload, "confirmation_token": token,
            "read_back_text": read_back,
            "dry_run_card": {"action_type": "undo", "record_id": record_id, "status": "awaiting_yes"},
            "expires_in_seconds": self._s.draft_ttl_seconds,
        }

    async def _undo_execute(self, session: SessionState, record_id: str, payload_id: str, token: str) -> dict:
        draft = self._load(payload_id)
        if draft is None or draft["action_type"] != "undo" or draft["session_id"] != session.session_id:
            return self._refuse(session, payload_id, "undo", "unknown_payload", "No such undo request. Start again.")
        if not tokens_match(token, draft["token_hash"]):
            return self._refuse(session, payload_id, "undo", "bad_token", "Confirmation token does not match. Do not undo.")
        if draft["status"] != "pending":
            return self._refuse(session, payload_id, "undo", f"draft_{draft['status']}",
                                "This undo request is no longer active.")
        reason, cancel = await self._yes_check(session, draft)
        if reason is not None:
            return self._yes_refusal(session, draft, reason, cancel)

        args = json.loads(draft["args_json"])
        original = self._db.one("SELECT * FROM drafts WHERE payload_id = ?", (args["original_payload_id"],))
        if original is None or original["status"] != "executed":
            self._finish(session, draft, "cancelled", result="refused", detail="not_undoable")
            return {"ok": False, "refused": True, "reason": "not_undoable", "message": "That action can no longer be undone."}
        if self._clock() - (original["executed_ts"] or 0) > self._s.undo_window_seconds:
            self._finish(session, draft, "cancelled", result="refused", detail="undo_window_expired")
            return {"ok": False, "refused": True, "reason": "undo_window_expired", "offer_handoff": True,
                    "message": "The undo window has passed. Offer a handoff to a supervisor instead."}

        if not self._claim(payload_id):
            return {"ok": False, "status": "in_progress", "message": "Already being processed."}
        try:
            await self._backend.cancel_record(record_id)
        except BackendTimeout:
            try:
                current = await self._backend.get_record(record_id)
            except BackendError:
                current = None
            if current and current.get("status") == "cancelled":
                return self._undo_done(session, draft, original, record_id)
            self._finish(session, draft, "unknown", result="failed", detail="unknown_outcome:undo_timeout")
            return {"ok": False, "status": "unknown",
                    "message": "The cancel was not confirmed. Do not retry. Tell the user honestly."}
        except BackendRejected as exc:
            self._finish(session, draft, "cancelled", result="failed", detail=f"rejected: {exc}"[:200])
            return {"ok": False, "status": "failed", "message": "The backend rejected the cancel. Offer a handoff."}
        except BackendError:
            self._finish(session, draft, "unknown", result="failed", detail="unknown_outcome:undo_error")
            return {"ok": False, "status": "unknown",
                    "message": "The cancel was not confirmed. Do not retry. Tell the user honestly."}
        return self._undo_done(session, draft, original, record_id)

    def _undo_done(self, session: SessionState, draft: dict, original: dict, record_id: str) -> dict:
        with self._db.transaction() as conn:
            conn.execute("UPDATE drafts SET status = 'executed', record_id = ?, executed_ts = ? WHERE payload_id = ?",
                         (record_id, self._clock(), draft["payload_id"]))
            conn.execute("UPDATE drafts SET status = 'undone' WHERE payload_id = ?", (original["payload_id"],))
            self._audit(conn, payload_id=original["payload_id"], action_type=original["action_type"],
                        session=session, result="undone", record_id=record_id)
        return {"ok": True, "status": "undone", "record_id": record_id,
                "message": f"{record_id} was cancelled. The record is kept for audit."}

    # ------------------------------------------------------------------ handoff
    async def request_handoff(self, session: SessionState, reason: str,
                              machine_id: str | None = None, urgency: str = "normal") -> dict:
        try:
            reason = clean_text(reason, 300, "reason")
            machine = normalize_machine_id(machine_id) if machine_id else None
        except ValidationError as exc:
            return {"ok": False, "error": "invalid_args", "message": str(exc)}
        urgency = urgency if urgency in URGENCIES else "normal"
        handoff_id = f"HND-L{uuid.uuid4().hex[:8].upper()}"
        status = "stored_locally"
        body = {"reason": reason, "machine_id": machine, "urgency": urgency,
                "session_id": session.session_id, "user_id": session.user_id}
        try:
            response = await self._backend.create_handoff(body)
            handoff_id = response["handoff_id"]
            status = response.get("status", "notified")
        except (BackendError, KeyError) as exc:
            log.warning("handoff stored locally; backend unavailable: %s", exc)
        with self._db.transaction() as conn:
            conn.execute(
                "INSERT INTO handoffs (id, session_id, user_id, machine_id, reason, urgency, summary, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (handoff_id, session.session_id, session.user_id, machine, reason, urgency,
                 reason[:300], utc_iso(self._clock())),
            )
            self._audit(conn, payload_id=f"handoff:{handoff_id}", action_type="handoff", session=session,
                        result="handoff", record_id=handoff_id, detail=f"status={status}")
        session.allowed_citations.add(handoff_id)
        message = ("A supervisor has been notified." if status == "notified"
                   else "The handoff is recorded. The supervisor notification may be delayed. Say so honestly.")
        return {"ok": True, "handoff_id": handoff_id, "status": status, "urgency": urgency,
                "machine_id": machine, "reason": reason, "message": message}

    # ------------------------------------------------------------------ UI
    def latest_pending(self, session: SessionState) -> dict | None:
        return self._db.one(
            "SELECT payload_id, action_type, args_json, read_back FROM drafts"
            " WHERE session_id = ? AND status = 'pending'"
            " ORDER BY created_ts DESC LIMIT 1", (session.session_id,))

    def cancel_from_ui(self, session: SessionState, payload_id: str) -> dict:
        """Non-destructive: the screen's Cancel button can stop a pending draft without voice."""
        draft = self._load(payload_id)
        if draft is None or draft["session_id"] != session.session_id or draft["status"] != "pending":
            return {"ok": False, "message": "Nothing to cancel."}
        self._finish(session, draft, "cancelled", result="refused", detail="cancelled_from_ui")
        return {"ok": True, "message": "Draft cancelled."}
