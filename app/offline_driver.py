"""Text driver. Runs whenever live voice is off (no GEMINI_API_KEY, or MODEL_PROVIDER=groq).

It routes typed text with fixed rules. Answers are worded by a Groq model when an answer writer
is supplied, and otherwise filled from templates. Every answer that the Groq model writes must pass
the same citation check as voice turns, or the template answer is used instead.

It calls the same ToolRouter as the live path, so the screen, the guards and the write path behave
the same. Writes are still decided by the fixed rules here, never by the model. It does not
interpret speech. Voice requires GEMINI_API_KEY.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Awaitable, Callable

from app.actions import ActionService
from app.answers import NOT_IN_SOURCES, AnswerWriter
from app.guards import (ValidationError, check_citations, check_confirmation, clean_text, extract_citations,
                        normalize_machine_id, tokenize)
from app.metrics import Metrics
from app.session_state import SessionState
from app.synonyms import canonical
from app.tools import ToolRouter, _action_event
from app.turns import close_turn

log = logging.getLogger(__name__)

SendJson = Callable[[dict], Awaitable[None]]

UNDO_WORDS = frozenset({"undo", "galat", "wrong", "cancel"})
HANDOFF_WORDS = frozenset({"supervisor", "insaan", "person", "handoff", "human", "manager"})
WRITE_WORDS = frozenset({"log", "fault", "ticket"})
MACHINE_IN_FREE_TEXT = re.compile(r"\b([A-Za-z]{1,2})[- ]?(\d{1,4})\b")
REFUSAL_TEXT = {
    "no_affirmative": "Ek short haan ya nahi bolein.",
    "too_long": "Short mein haan ya nahi bolein.",
    "negation": "Theek hai. Kya badalna hai?",
    "cancelled_by_user": "Draft cancel kar diya.",
    "readback_not_delivered": "Pehle read-back sunein, phir haan bolein.",
    "expired": "Draft expire ho gaya. Dobara banata hoon.",
    "empty_transcript": "Phir se bolein.",
    "low_confidence": "Phir se bolein.",
}


def _first_machine(text: str) -> str | None:
    for letters, digits in MACHINE_IN_FREE_TEXT.findall(text):
        try:
            return normalize_machine_id(f"{letters}-{digits}")
        except ValidationError:
            continue
    return None


def _first_sentence(text: str) -> str:
    return text.split(". ")[0].strip().rstrip(".")


class OfflineDriver:
    def __init__(self, *, session: SessionState, router: ToolRouter, actions: ActionService,
                 metrics: Metrics, send_json: SendJson, max_words: int, min_confidence: float,
                 answers: AnswerWriter | None = None):
        self._session = session
        self._router = router
        self._actions = actions
        self._metrics = metrics
        self._send = send_json
        self._max_words = max_words
        self._min_confidence = min_confidence
        self._answers = answers

    async def handle(self, raw_text: str) -> None:
        try:
            text = clean_text(raw_text, 500, "text")
        except ValidationError as exc:
            await self._send({"type": "notice", "level": "warning", "message": str(exc)})
            return
        self._session.add_typed_utterance(text)
        await self._send({"type": "transcript", "role": "user", "text": text, "final": True})

        tokens = set(tokenize(text))
        machine = _first_machine(text)
        pending = self._actions.latest_pending(self._session)
        verdict = check_confirmation(text, None, max_words=self._max_words,
                                     min_confidence=self._min_confidence).reason
        if pending and verdict in ("ok", "negation", "too_long"):
            reply = await self._answer_pending(pending)
        elif tokens & UNDO_WORDS and self._session.records:
            reply = await self._call("undo_action", {"record_id": self._session.records[-1]})
        elif tokens & HANDOFF_WORDS:
            reply = await self._call("request_handoff", {"reason": text[:300], "machine_id": machine,
                                                         "urgency": "normal"})
        elif tokens & WRITE_WORDS and machine:
            context = await self._search(text, machine)  # knowledge first, as in spec 8.1
            symptom = "unusual noise" if any(canonical(t) == "noise" for t in tokens) else "fault reported by supervisor"
            draft = await self._call("draft_action", {"action_type": "log_fault",
                                                      "args": {"machine_id": machine, "symptom": symptom}})
            reply = f"{context} {draft}"
        else:
            reply = await self._search(text, machine)

        await self._send({"type": "transcript", "role": "agent", "text": reply, "final": True})
        self._session.agent_text.append(reply)
        await close_turn(self._session, self._metrics, self._send)

    async def _call(self, name: str, args: dict) -> str:
        outcome = await self._router.dispatch(self._session, name, args)
        for event in outcome.ui_events:
            await self._send(event)
        payload = outcome.payload
        pid = payload.get("payload_id")
        if isinstance(pid, str) and payload.get("confirmation_token"):
            self._session.mark_delivered(pid)
        if payload.get("read_back_text"):
            return payload["read_back_text"]
        return payload.get("message") or "Ek second."

    async def _answer_pending(self, pending: dict) -> str:
        token = self._session.held_tokens.get(pending["payload_id"], "")
        if pending["action_type"] == "undo":
            record_id = json.loads(pending["args_json"])["record_id"]
            result = await self._actions.undo_action(self._session, record_id,
                                                     payload_id=pending["payload_id"], confirmation_token=token)
        else:
            result = await self._actions.execute_action(self._session, pending["payload_id"], token)
        await self._send(_action_event(result))
        self._metrics.observe_action(result.get("status") or ("refused" if result.get("refused") else "failed"))
        if result.get("record_id") and result.get("status") in ("executed", "undone"):
            return f"{result['record_id']} {'cancel ho gaya' if result['status'] == 'undone' else 'log ho gaya'}."
        return REFUSAL_TEXT.get(result.get("reason", ""), result.get("message") or "Ek second.")

    async def _search(self, text: str, machine: str | None) -> str:
        outcome = await self._router.dispatch(self._session, "search_knowledge",
                                              {"query": text, "machine_id": machine})
        for event in outcome.ui_events:
            await self._send(event)
        payload = outcome.payload
        chunks = payload.get("chunks", [])
        if payload["status"] == "none" or not chunks:
            reply = "Is baare mein kuch relevant nahi mila. Fault log, ticket, ya handoff, kya karun?"
            if payload.get("handoff_recommended"):
                reply += " Do baar nahi mila, to supervisor ko bhejta hoon."
                await self._call("request_handoff", {"reason": "no relevant knowledge found twice",
                                                     "machine_id": machine, "urgency": "normal"})
            return reply
        reply = await self._written_answer(text, payload) or self._template_answer(payload)
        if payload.get("safety_critical"):
            reply += " Yeh safety step hai. Supervisor se confirm karna hoga."
            await self._call("request_handoff", {"reason": "safety-critical step; supervisor decision needed",
                                                 "machine_id": machine, "urgency": "urgent"})
        return reply

    def _template_answer(self, payload: dict) -> str:
        top = payload["chunks"][0]
        prefix = "Source adhoora hai: " if payload["status"] == "weak" else ""
        return f"{prefix}{top['title']}: {_first_sentence(top['text'])} [{top['chunk_id']}]"

    async def _written_answer(self, question: str, payload: dict) -> str | None:
        """A Groq-written answer, accepted only if it passes the citation check. None = use the template."""
        if self._answers is None:
            return None
        chunks = payload["chunks"]
        written = await self._answers.write(question, chunks, payload["status"], self._session.language)
        if written is None:
            return None
        if written == NOT_IN_SOURCES:
            return "Is baare mein source mein clear jawab nahi mila."
        if not extract_citations(written):
            log.warning("written answer has no citation; using template")
            return None
        allowed_ids = {c["chunk_id"] for c in chunks}
        allowed_machines = {c["machine_id"] for c in chunks if c.get("machine_id")}
        if check_citations(written, allowed_ids, allowed_machines):
            log.warning("written answer cites something that was not retrieved; using template")
            return None
        return written

    async def cancel_draft(self, payload_id: str) -> None:
        for event in self._router.cancel_from_ui(self._session, payload_id):
            await self._send(event)
