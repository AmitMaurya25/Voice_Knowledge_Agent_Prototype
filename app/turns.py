"""Turn boundary handling, shared by the live bridge and the offline driver."""

from __future__ import annotations

from typing import Awaitable, Callable

from app.guards import check_citations
from app.metrics import Metrics
from app.session_state import SessionState


async def close_turn(session: SessionState, metrics: Metrics,
                     send_json: Callable[[dict], Awaitable[None]]) -> None:
    session.mark_turn_complete()
    text, allowed_ids, allowed_machines = session.take_turn_text()
    if text:
        missing = check_citations(text, allowed_ids, allowed_machines)
        metrics.observe_citation(not missing)
        await send_json({"type": "citation_check", "ok": not missing, "missing": missing})
    await send_json({"type": "turn_complete"})
