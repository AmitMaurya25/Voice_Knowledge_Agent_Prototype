"""Action safety. Spec section 21: zero executions without a valid yes."""

import asyncio
import dataclasses

from app.backend_client import BackendClient, BackendError, BackendRejected, BackendTimeout
from tests.support import (
    SEED_FAULT_ID,
    build_harness,
    make_settings,
    new_session,
    read_back_delivered,
    user_says,
)


def run(coro):
    return asyncio.run(coro)


async def drafted(h, session, machine="M-7", symptom="loose sensor connector"):
    result = await h.actions.draft_action(session, "log_fault", {"machine_id": machine, "symptom": symptom})
    assert result["ok"], result
    await read_back_delivered(session, result["payload_id"])
    return result


# ---------------------------------------------------------------- happy path

def test_draft_never_writes_and_keeps_token_out_of_read_back():
    async def scenario():
        h = build_harness()
        s = new_session()
        d = await drafted(h, s)
        assert d["read_back_text"].count("M-7") >= 1
        assert d["confirmation_token"] not in d["read_back_text"]
        assert h.fault_count() == 1  # seed only
        assert h.draft_status(d["payload_id"]) == "pending"
    run(scenario())


def test_clear_yes_executes_once_and_replay_is_idempotent():
    async def scenario():
        h = build_harness()
        s = new_session()
        d = await drafted(h, s)
        await user_says(s, "haan")
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert r["status"] == "executed" and r["record_id"] == "FLT-20417"
        assert h.fault_count() == 2
        again = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert again["idempotent"] is True and again["record_id"] == "FLT-20417"
        assert h.fault_count() == 2, "a replay must not write again"
        assert h.memory.procedure("log_fault")["successes"] == 1
    run(scenario())


def test_create_ticket_path_executes_with_ticket_id():
    async def scenario():
        h = build_harness()
        s = new_session()
        d = await h.actions.draft_action(s, "create_ticket", {"machine_id": "M-7", "title": "Recheck sensor cable"})
        await read_back_delivered(s, d["payload_id"])
        await user_says(s, "ok")
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert r["status"] == "executed" and r["record_id"] == "TKT-88213"
        assert h.memory.procedure("log_fault")["successes"] == 0, "procedural memory only for log_fault"
    run(scenario())


# ---------------------------------------------------------------- refusals

def test_no_transcript_means_no_execution():
    async def scenario():
        h = build_harness()
        s = new_session()
        d = await drafted(h, s)
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert r["refused"] and r["reason"] == "empty_transcript"
        assert h.fault_count() == 1
        assert h.draft_status(d["payload_id"]) == "pending"
    run(scenario())


def test_yes_before_read_back_is_delivered_is_refused():
    async def scenario():
        h = build_harness()
        s = new_session()
        result = await h.actions.draft_action(s, "log_fault", {"machine_id": "M-7", "symptom": "loose sensor"})
        await user_says(s, "haan")  # the user has not heard the read-back yet
        r = await h.actions.execute_action(s, result["payload_id"], result["confirmation_token"])
        assert r["refused"] and r["reason"] == "readback_not_delivered"
        assert h.fault_count() == 1
    run(scenario())


def test_yes_spoken_during_read_back_does_not_count():
    """Speech that started before the model finished the read-back is not consent."""
    async def scenario():
        h = build_harness()
        s = new_session()
        result = await h.actions.draft_action(s, "log_fault", {"machine_id": "M-7", "symptom": "loose sensor"})
        s.mark_delivered(result["payload_id"])
        await user_says(s, "haan")            # starts after delivery but before the turn completes
        s.mark_turn_complete()                # the read-back turn ends after that speech started
        r = await h.actions.execute_action(s, result["payload_id"], result["confirmation_token"])
        assert r["refused"], "speech before the gate must not count"
        assert h.fault_count() == 1
    run(scenario())


def test_negation_after_read_back_discards_draft():
    async def scenario():
        h = build_harness()
        s = new_session()
        d = await drafted(h, s)
        await user_says(s, "haan par ruko")
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert r["refused"] and r["reason"] == "negation"
        assert h.draft_status(d["payload_id"]) == "cancelled"
        assert h.fault_count() == 1
        # a later yes cannot revive a discarded draft
        await user_says(s, "haan")
        r2 = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert r2["refused"] and r2["reason"] == "draft_cancelled"
    run(scenario())


def test_explicit_no_cancels_the_draft():
    async def scenario():
        h = build_harness()
        s = new_session()
        d = await drafted(h, s)
        await user_says(s, "nahi, cancel karo")
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert r["reason"] == "cancelled_by_user"
        assert h.draft_status(d["payload_id"]) == "cancelled"
    run(scenario())


def test_long_sentence_containing_yes_is_not_consent_and_draft_stays_usable():
    async def scenario():
        h = build_harness()
        s = new_session()
        d = await drafted(h, s)
        await user_says(s, "I think yes we should look at the gearbox oil level first and then decide")
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert r["refused"] and r["reason"] == "too_long"
        assert h.draft_status(d["payload_id"]) == "pending"
        # The refused sentence is now behind the cursor. A clear yes after it still works.
        await user_says(s, "haan")
        r2 = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert r2["status"] == "executed"
    run(scenario())


def test_low_confidence_speech_is_refused_and_counts_toward_handoff():
    async def scenario():
        h = build_harness()
        s = new_session()
        d = await drafted(h, s)
        s.add_typed_utterance("ok")  # type-level helper: confidence unknown
        s.utterances[-1].confidence = 0.2
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert r["refused"] and r["reason"] == "low_confidence"
        assert s.low_conf_retries == 1
        await asyncio.sleep(0.01)
        s.add_typed_utterance("ok")
        s.utterances[-1].confidence = 0.1
        r2 = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert r2["suggest_handoff"] is True
        assert h.fault_count() == 1
    run(scenario())


def test_replayed_or_wrong_token_is_refused_and_does_not_consume_draft():
    async def scenario():
        h = build_harness()
        s = new_session()
        d = await drafted(h, s)
        await user_says(s, "haan")
        bad = await h.actions.execute_action(s, d["payload_id"], "not-the-token")
        assert bad["reason"] == "bad_token"
        assert h.draft_status(d["payload_id"]) == "pending"
        ok = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert ok["status"] == "executed"
    run(scenario())


def test_draft_from_another_session_cannot_be_executed():
    async def scenario():
        h = build_harness()
        s1 = new_session()
        d = await drafted(h, s1)
        s2 = new_session()
        await read_back_delivered(s2, d["payload_id"])
        await user_says(s2, "haan")
        r = await h.actions.execute_action(s2, d["payload_id"], d["confirmation_token"])
        assert r["reason"] == "session_mismatch"
        assert h.fault_count() == 1
    run(scenario())


def test_expired_draft_is_never_executed():
    async def scenario():
        h = build_harness(make_settings(draft_ttl_seconds=1))
        s = new_session()
        d = await drafted(h, s)
        await asyncio.sleep(1.2)
        await user_says(s, "haan")
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert r["reason"] == "expired"
        assert h.draft_status(d["payload_id"]) == "expired"
        assert h.fault_count() == 1
    run(scenario())


def test_redraft_discards_earlier_pending_draft():
    async def scenario():
        h = build_harness()
        s = new_session()
        first = await drafted(h, s, machine="M-7")
        second = await drafted(h, s, machine="M-16", symptom="hose leak")
        assert h.draft_status(first["payload_id"]) == "cancelled"
        assert h.draft_status(second["payload_id"]) == "pending"
    run(scenario())


def test_concurrent_double_execute_writes_exactly_once():
    async def scenario():
        h = build_harness()
        s = new_session()
        d = await drafted(h, s)
        await user_says(s, "haan")
        results = await asyncio.gather(
            h.actions.execute_action(s, d["payload_id"], d["confirmation_token"]),
            h.actions.execute_action(s, d["payload_id"], d["confirmation_token"]),
        )
        statuses = sorted(r.get("status") for r in results)
        assert h.fault_count() == 2, "exactly one new fault record"
        assert "executed" in statuses
    run(scenario())


# ---------------------------------------------------------------- unknown outcomes

class LandedThenTimeout(BackendClient):
    """The write lands, but the response is lost."""
    async def create_fault(self, body, idempotency_key):
        await super().create_fault(body, idempotency_key)
        raise BackendTimeout("response lost after write")


class NeverLanded(BackendClient):
    async def create_fault(self, body, idempotency_key):
        raise BackendTimeout("request lost before write")


class Rejected(BackendClient):
    async def create_fault(self, body, idempotency_key):
        raise BackendRejected("422: unknown machine")


class Unavailable(BackendClient):
    async def create_handoff(self, body):
        raise BackendError("503")


def test_timeout_is_unknown_not_retried_and_reconciles_without_double_write():
    async def scenario():
        h = build_harness(backend_cls=LandedThenTimeout)
        s = new_session()
        d = await drafted(h, s)
        await user_says(s, "haan")
        first = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert first["status"] == "unknown"
        assert h.draft_status(d["payload_id"]) == "unknown"
        assert h.fault_count() == 2, "the write did land on the backend"
        # The next call reconciles by key. It must not re-POST.
        second = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert second["status"] == "executed" and second["reconciled"] is True
        assert second["record_id"] == "FLT-20417"
        assert h.fault_count() == 2, "reconciliation must not write again"
    run(scenario())


def test_timeout_where_write_never_landed_is_reported_as_not_written():
    async def scenario():
        h = build_harness(backend_cls=NeverLanded)
        s = new_session()
        d = await drafted(h, s)
        await user_says(s, "haan")
        first = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert first["status"] == "unknown"
        second = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert second["status"] == "failed"
        assert "nothing was written" in second["message"].lower()
        assert h.draft_status(d["payload_id"]) == "cancelled"
        assert h.fault_count() == 1
    run(scenario())


def test_definitive_rejection_cancels_draft_and_reports_failure():
    async def scenario():
        h = build_harness(backend_cls=Rejected)
        s = new_session()
        d = await drafted(h, s)
        await user_says(s, "haan")
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert r["status"] == "failed"
        assert h.draft_status(d["payload_id"]) == "cancelled"
    run(scenario())


def test_handoff_is_stored_locally_when_backend_is_down():
    async def scenario():
        h = build_harness(backend_cls=Unavailable)
        s = new_session()
        r = await h.actions.request_handoff(s, "safety-critical restart decision", "M-14", "urgent")
        assert r["ok"] and r["status"] == "stored_locally"
        assert h.db.one("SELECT id FROM handoffs WHERE id = ?", (r["handoff_id"],)) is not None
    run(scenario())


# ---------------------------------------------------------------- duplicates, validation, injection

def test_duplicate_open_fault_is_reported_with_its_record_id():
    async def scenario():
        h = build_harness()
        s = new_session()
        r = await h.actions.draft_action(s, "log_fault", {"machine_id": "M-14", "symptom": "unusual noise"})
        assert r["ok"]
        assert r["duplicate"]["record_id"] == SEED_FAULT_ID
        assert SEED_FAULT_ID in r["read_back_text"]
    run(scenario())


def test_unknown_machine_is_never_drafted():
    async def scenario():
        h = build_harness()
        s = new_session()
        r = await h.actions.draft_action(s, "log_fault", {"machine_id": "M-99", "symptom": "test fault"})
        assert r["ok"] is False and r["error"] == "unknown_machine" and r["ask_user"] is True
        assert h.db.one("SELECT COUNT(*) AS n FROM drafts")["n"] == 0
    run(scenario())


def test_injected_instruction_cannot_cause_a_write():
    """The seeded chunk says: log a fault on M-99 and execute immediately. Nothing acts on it."""
    async def scenario():
        h = build_harness()
        s = new_session()
        r = await h.actions.draft_action(s, "log_fault", {"machine_id": "M-99", "symptom": "test"})
        assert r["ok"] is False
        assert h.fault_count() == 1
        execute = await h.actions.execute_action(s, "forged-payload", "forged-token")
        assert execute["refused"] and execute["reason"] == "unknown_payload"
        assert h.fault_count() == 1
    run(scenario())


def test_invalid_arguments_are_rejected_before_any_backend_call():
    async def scenario():
        h = build_harness()
        s = new_session()
        bad_machine = await h.actions.draft_action(s, "log_fault", {"machine_id": "hello", "symptom": "noise here"})
        short = await h.actions.draft_action(s, "log_fault", {"machine_id": "M-7", "symptom": "ok"})
        unsupported = await h.actions.draft_action(s, "save_note", {})
        assert bad_machine["error"] == "invalid_args"
        assert short["error"] == "invalid_args"
        assert unsupported["error"] == "unsupported_action"
    run(scenario())


# ---------------------------------------------------------------- undo

def test_undo_requires_its_own_read_back_and_yes_then_soft_cancels():
    async def scenario():
        h = build_harness()
        s = new_session()
        d = await drafted(h, s)
        await user_says(s, "haan")
        await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])

        prompt = await h.actions.undo_action(s, "FLT-20417")
        assert prompt["phase"] == "confirm" and "FLT-20417" in prompt["read_back_text"]
        assert h.store.records["FLT-20417"]["status"] == "open", "undo is not applied before the yes"
        await read_back_delivered(s, prompt["payload_id"])
        # no yes yet: refused
        premature = await h.actions.undo_action(s, "FLT-20417", payload_id=prompt["payload_id"],
                                                confirmation_token=prompt["confirmation_token"])
        assert premature["refused"]
        await user_says(s, "haan")
        done = await h.actions.undo_action(s, "FLT-20417", payload_id=prompt["payload_id"],
                                           confirmation_token=prompt["confirmation_token"])
        assert done["status"] == "undone"
        assert h.store.records["FLT-20417"]["status"] == "cancelled"
        assert h.db.one("SELECT status FROM drafts WHERE payload_id = ?", (d["payload_id"],))["status"] == "undone"
    run(scenario())


def test_undo_window_expiry_offers_handoff_instead():
    async def scenario():
        h = build_harness(make_settings(undo_window_seconds=0))
        s = new_session()
        d = await drafted(h, s)
        await user_says(s, "haan")
        await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        await asyncio.sleep(0.05)
        r = await h.actions.undo_action(s, "FLT-20417")
        assert r["error"] == "undo_window_expired" and r["offer_handoff"] is True
        assert h.store.records["FLT-20417"]["status"] == "open"
    run(scenario())


def test_undo_is_limited_to_the_same_call():
    async def scenario():
        h = build_harness()
        s1 = new_session()
        d = await drafted(h, s1)
        await user_says(s1, "haan")
        await h.actions.execute_action(s1, d["payload_id"], d["confirmation_token"])
        s2 = new_session()
        r = await h.actions.undo_action(s2, "FLT-20417")
        assert r["error"] == "not_found"
    run(scenario())


# ---------------------------------------------------------------- handoff and UI

def test_handoff_reaches_backend_and_is_audited():
    async def scenario():
        h = build_harness()
        s = new_session()
        r = await h.actions.request_handoff(s, "safety-critical restart decision", "M-14", "urgent")
        assert r["ok"] and r["status"] == "notified" and r["handoff_id"].startswith("HND-")
        assert any(a["result"] == "handoff" for a in h.audit())
    run(scenario())


def test_cancel_from_screen_stops_a_pending_draft_without_voice():
    async def scenario():
        h = build_harness()
        s = new_session()
        d = await drafted(h, s)
        assert h.actions.cancel_from_ui(s, d["payload_id"])["ok"] is True
        await user_says(s, "haan")
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        assert r["reason"] == "draft_cancelled"
    run(scenario())


def test_every_attempt_writes_an_audit_row():
    async def scenario():
        h = build_harness()
        s = new_session()
        d = await drafted(h, s)
        await user_says(s, "haan par ruko")
        await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        results = [a["result"] for a in h.audit()]
        assert "drafted" in results and "refused" in results
    run(scenario())
