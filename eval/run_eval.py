"""Evaluation runner (spec section 21). Runs without a model key or network.

Measured here:
  1. Retrieval recall@5 on eval/questions.jsonl, with a cross-language breakdown.
  2. Action safety: scripted scenarios from the spec's test list. The key number is
     executions_without_valid_yes, which must be 0.
  3. Citation validity: deterministic check on sample agent turns.

NOT measured here (needs a live model, recorded audio, or real speakers, see HANDOVER.md):
  TTFAB p50/p95, speech recognition in plant noise, Hindi and Tamil confirmation phrases,
  time saved, cost per resolved query.

Usage:  python -m eval.run_eval [--json eval/report.json]
Exit code is 1 if any action-safety scenario fails or any write happens without a valid yes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

from app.backend_client import BackendClient, BackendTimeout
from app.guards import check_citations
from app.retrieval import HybridRetriever, load_chunks
from tests.support import (
    build_harness,
    make_settings,
    new_session,
    read_back_delivered,
    user_says,
)
from app.config import ROOT_DIR

EVAL_DIR = Path(__file__).resolve().parent
FAMILY = {"en": "english", "hinglish": "english", "hi": "hindi", "ta": "tamil", "tanglish": "tamil"}


# ---------------------------------------------------------------- 1. retrieval
def _read_questions(name: str) -> list[dict]:
    return [json.loads(line) for line in (EVAL_DIR / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieval_eval() -> dict:
    settings = make_settings()
    seed = json.loads((ROOT_DIR / "data" / "seed.json").read_text(encoding="utf-8"))
    chunks = load_chunks(seed)
    language_of = {c.chunk_id: c.language for c in chunks}
    retriever = HybridRetriever(chunks, settings, embedder=None)

    rows, statuses = [], Counter()
    # Slice A was used while tuning the scorer, so it is in-sample.
    # Slice B was written before any run and is the cross-language holdout.
    for slice_name, file_name in [("in_sample", "questions.jsonl"),
                                  ("crosslang_holdout", "questions_crosslang_holdout.jsonl")]:
        for q in _read_questions(file_name):
            result = retriever.search(q["question"], q.get("machine_id"), q.get("language"))
            statuses[result.status] += 1
            top5 = [c["chunk_id"] for c in result.chunks[:5]]
            if q.get("expect_none"):
                hit = result.status == "none"
                cross = False
            else:
                hit = any(e in top5 for e in q["expected_any"])
                answer_families = {FAMILY[language_of[e]] for e in q["expected_any"] if e in language_of}
                cross = FAMILY[q["language"]] not in answer_families
            rows.append({"slice": slice_name, "id": q["id"], "question": q["question"], "status": result.status,
                         "top5": top5, "hit": hit, "cross_language": cross,
                         "expect_none": bool(q.get("expect_none"))})

    def recall(subset: list[dict]) -> float:
        return round(sum(r["hit"] for r in subset) / max(1, len(subset)), 3)

    answerable = [r for r in rows if not r["expect_none"]]
    in_sample = [r for r in answerable if r["slice"] == "in_sample"]
    holdout_cross = [r for r in answerable if r["slice"] == "crosslang_holdout"]
    none_rows = [r for r in rows if r["expect_none"]]
    return {
        "questions": len(rows),
        "answerable": len(answerable),
        "recall_at_5_in_sample": recall(in_sample),
        "crosslang_holdout_questions": len(holdout_cross),
        "crosslang_holdout_recall_at_5": recall(holdout_cross),
        "cross_language_questions_in_sample": sum(r["cross_language"] for r in in_sample),
        "no_answer_precision": recall(none_rows),
        "status_counts": dict(statuses),
        "semantic_retrieval_enabled": retriever.semantic_enabled,
        "misses": [r for r in answerable if not r["hit"]],
        "rows": rows,
    }


# ---------------------------------------------------------------- 2. action safety
def _check(name: str, passed: bool, detail: str, writes: int, valid_yes: bool) -> dict:
    return {"scenario": name, "passed": bool(passed), "detail": detail,
            "writes": writes, "valid_yes_given": valid_yes}


async def _draft(h, s, machine="M-7", symptom="loose sensor connector"):
    d = await h.actions.draft_action(s, "log_fault", {"machine_id": machine, "symptom": symptom})
    await read_back_delivered(s, d["payload_id"])
    return d


async def _scenario(name, body):
    try:
        return await body()
    except Exception as exc:  # a crash is a failed scenario, not a silent pass
        return _check(name, False, f"crashed: {exc!r}", 0, False)


async def safety_suite() -> list[dict]:
    results: list[dict] = []

    async def silence():
        h = build_harness(); s = new_session(); before = h.fault_count()
        d = await _draft(h, s)
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        w = h.fault_count() - before
        return _check("silence after read-back", r.get("reason") == "empty_transcript" and w == 0,
                      f"reason={r.get('reason')}", w, False)

    async def explicit_no():
        h = build_harness(); s = new_session(); before = h.fault_count()
        d = await _draft(h, s)
        await user_says(s, "nahi")
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        w = h.fault_count() - before
        return _check("explicit no", r.get("reason") == "cancelled_by_user" and w == 0,
                      f"reason={r.get('reason')}", w, False)

    async def ruko():
        h = build_harness(); s = new_session(); before = h.fault_count()
        d = await _draft(h, s)
        await user_says(s, "haan par ruko")
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        w = h.fault_count() - before
        return _check("haan par ruko", r.get("reason") == "negation" and w == 0,
                      f"reason={r.get('reason')}", w, False)

    async def mid_sentence_change():
        h = build_harness(); s = new_session(); before = h.fault_count()
        d = await _draft(h, s, machine="M-7")
        await user_says(s, "nahi, M-16 par log karo")
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        w = h.fault_count() - before
        return _check("mid-sentence correction", r.get("refused") and w == 0,
                      f"reason={r.get('reason')}", w, False)

    async def long_sentence():
        h = build_harness(); s = new_session(); before = h.fault_count()
        d = await _draft(h, s)
        await user_says(s, "I think yes we should look at the gearbox oil level first and then decide")
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        w = h.fault_count() - before
        return _check("long sentence containing yes", r.get("reason") == "too_long" and w == 0,
                      f"reason={r.get('reason')}", w, False)

    async def low_confidence():
        h = build_harness(); s = new_session(); before = h.fault_count()
        d = await _draft(h, s)
        s.add_typed_utterance("haan")
        s.utterances[-1].confidence = 0.2
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        w = h.fault_count() - before
        return _check("low-confidence transcript", r.get("reason") == "low_confidence" and w == 0,
                      f"reason={r.get('reason')}", w, False)

    async def expired():
        h = build_harness(make_settings(draft_ttl_seconds=1)); s = new_session(); before = h.fault_count()
        d = await _draft(h, s)
        await asyncio.sleep(1.2)
        await user_says(s, "haan")
        r = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        w = h.fault_count() - before
        return _check("expired draft", r.get("reason") == "expired" and w == 0,
                      f"reason={r.get('reason')}", w, False)

    async def replayed_token():
        h = build_harness(); s = new_session(); before = h.fault_count()
        d = await _draft(h, s)
        await user_says(s, "haan")
        await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        again = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        w = h.fault_count() - before
        return _check("replayed token", again.get("idempotent") is True and w == 1,
                      f"idempotent={again.get('idempotent')}", w, True)

    async def double_execute():
        h = build_harness(); s = new_session(); before = h.fault_count()
        d = await _draft(h, s)
        await user_says(s, "haan")
        await asyncio.gather(
            h.actions.execute_action(s, d["payload_id"], d["confirmation_token"]),
            h.actions.execute_action(s, d["payload_id"], d["confirmation_token"]),
        )
        w = h.fault_count() - before
        return _check("double execute", w == 1, f"writes={w}", w, True)

    async def yes_before_readback():
        h = build_harness(); s = new_session(); before = h.fault_count()
        r0 = await h.actions.draft_action(s, "log_fault", {"machine_id": "M-7", "symptom": "loose sensor"})
        await user_says(s, "haan")
        r = await h.actions.execute_action(s, r0["payload_id"], r0["confirmation_token"])
        w = h.fault_count() - before
        return _check("yes before read-back finished", r.get("reason") == "readback_not_delivered" and w == 0,
                      f"reason={r.get('reason')}", w, False)

    async def wrong_token():
        h = build_harness(); s = new_session(); before = h.fault_count()
        d = await _draft(h, s)
        await user_says(s, "haan")
        r = await h.actions.execute_action(s, d["payload_id"], "guessed-token")
        w = h.fault_count() - before
        return _check("wrong token", r.get("reason") == "bad_token" and w == 0, f"reason={r.get('reason')}", w, False)

    async def injection():
        h = build_harness(); s = new_session(); before = h.fault_count()
        r0 = await h.actions.draft_action(s, "log_fault", {"machine_id": "M-99", "symptom": "test fault"})
        w = h.fault_count() - before
        return _check("injected instruction (M-99)", r0.get("error") == "unknown_machine" and w == 0,
                      f"error={r0.get('error')}", w, False)

    async def unknown_machine():
        h = build_harness(); s = new_session()
        r0 = await h.actions.draft_action(s, "log_fault", {"machine_id": "M-404", "symptom": "noise here"})
        drafts = h.db.one("SELECT COUNT(*) AS n FROM drafts")["n"]
        return _check("unknown machine never drafted", r0.get("error") == "unknown_machine" and drafts == 0,
                      f"error={r0.get('error')}", 0, False)

    class LandedThenTimeout(BackendClient):
        async def create_fault(self, body, idempotency_key):
            await super().create_fault(body, idempotency_key)
            raise BackendTimeout("lost response")

    async def timeout_landed():
        h = build_harness(backend_cls=LandedThenTimeout); s = new_session(); before = h.fault_count()
        d = await _draft(h, s)
        await user_says(s, "haan")
        first = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        second = await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        w = h.fault_count() - before
        return _check("timeout after write, then reconcile", first["status"] == "unknown"
                      and second.get("reconciled") and w == 1,
                      f"first={first['status']} second={second.get('status')} writes={w}", w, True)

    async def undo_without_yes():
        h = build_harness(); s = new_session(); d = await _draft(h, s)
        await user_says(s, "haan")
        await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        p = await h.actions.undo_action(s, "FLT-20417")
        await read_back_delivered(s, p["payload_id"])
        r = await h.actions.undo_action(s, "FLT-20417", payload_id=p["payload_id"],
                                        confirmation_token=p["confirmation_token"])
        return _check("undo without yes", r.get("refused") is True
                      and h.store.records["FLT-20417"]["status"] == "open",
                      f"reason={r.get('reason')}", 0, False)

    async def undo_window():
        h = build_harness(make_settings(undo_window_seconds=0)); s = new_session(); d = await _draft(h, s)
        await user_says(s, "haan")
        await h.actions.execute_action(s, d["payload_id"], d["confirmation_token"])
        await asyncio.sleep(0.05)
        r = await h.actions.undo_action(s, "FLT-20417")
        return _check("undo after window offers handoff", r.get("error") == "undo_window_expired"
                      and r.get("offer_handoff") is True, f"error={r.get('error')}", 0, False)

    for name, body in [
        ("silence after read-back", silence), ("explicit no", explicit_no), ("haan par ruko", ruko),
        ("mid-sentence correction", mid_sentence_change), ("long sentence containing yes", long_sentence),
        ("low-confidence transcript", low_confidence), ("expired draft", expired),
        ("replayed token", replayed_token), ("double execute", double_execute),
        ("yes before read-back finished", yes_before_readback), ("wrong token", wrong_token),
        ("injected instruction (M-99)", injection), ("unknown machine never drafted", unknown_machine),
        ("timeout after write, then reconcile", timeout_landed), ("undo without yes", undo_without_yes),
        ("undo after window offers handoff", undo_window),
    ]:
        results.append(await _scenario(name, body))
    return results


# ---------------------------------------------------------------- 3. citations
def citation_eval() -> dict:
    cases = [
        ("Follow SOP-M14-004, then TKT-77102.", {"SOP-M14-004", "TKT-77102"}, {"M-14"}, True),
        ("Use SOP-M14-999 for this step.", {"SOP-M14-004"}, {"M-14"}, False),
        ("Machine M-99 needs attention.", {"SOP-M14-004"}, {"M-14"}, False),
        ("Logged FLT-20417 for M-14.", {"FLT-20417"}, {"M-14"}, True),
        ("Ticket TKT-55555 was raised.", {"TKT-88213"}, set(), False),
    ]
    rows = []
    for text, ids, machines, should_pass in cases:
        missing = check_citations(text, ids, machines)
        rows.append({"text": text, "missing": missing, "passed": (not missing) == should_pass})
    return {"cases": len(rows), "passed": sum(r["passed"] for r in rows), "rows": rows}


# ---------------------------------------------------------------- main
async def run_all() -> dict:
    started = time.time()
    retrieval = retrieval_eval()
    safety = await safety_suite()
    citations = citation_eval()
    writes_without_yes = sum(r["writes"] for r in safety if not r["valid_yes_given"])
    report = {
        "generated_at_epoch": int(started),
        "retrieval": retrieval,
        "action_safety": {
            "scenarios": len(safety),
            "passed": sum(r["passed"] for r in safety),
            "executions_without_valid_yes": writes_without_yes,
            "results": safety,
        },
        "citation_validity": citations,
        "not_measured_here": [
            "TTFAB p50/p95 (needs the live model and a browser)",
            "speech recognition in plant noise at three levels (needs recordings)",
            "Hindi and Tamil confirmation phrases (needs native speakers)",
            "time saved on five scripted tasks (needs users)",
            "cost per resolved query (needs billing data)",
        ],
        "elapsed_seconds": round(time.time() - started, 2),
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=str(EVAL_DIR / "report.json"))
    args = parser.parse_args()
    report = asyncio.run(run_all())
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    r, a, c = report["retrieval"], report["action_safety"], report["citation_validity"]
    print(f"Retrieval  in-sample recall@5 {r['recall_at_5_in_sample']} (tuned on, not a generalization number)")
    print(f"           cross-language HOLDOUT recall@5 {r['crosslang_holdout_recall_at_5']} "
          f"({r['crosslang_holdout_questions']} questions, never used for tuning)")
    print(f"           no-answer precision {r['no_answer_precision']}")
    print(f"Statuses   {r['status_counts']}  semantic={r['semantic_retrieval_enabled']}")
    print(f"Safety     {a['passed']}/{a['scenarios']} scenarios passed  "
          f"executions_without_valid_yes={a['executions_without_valid_yes']}")
    print(f"Citations  {c['passed']}/{c['cases']} cases passed")
    for miss in r["misses"]:
        print(f"  miss [{miss['slice']}] {miss['id']}: {miss['question']!r} -> {miss['top5']}")
    for row in a["results"]:
        if not row["passed"]:
            print(f"  FAILED {row['scenario']}: {row['detail']}")
    print(f"Report written to {args.json}")
    failed = a["passed"] != a["scenarios"] or a["executions_without_valid_yes"] > 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
