"""Mock ERP/CMMS backend. Implements spec section 14 plus two extensions:
GET /v1/records/{id} and GET /v1/records/by-key/{key} (used to reconcile unknown writes).

Stands in for a real system. It holds no real credentials or customer data.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from app.guards import MACHINE_RE


class FaultIn(BaseModel):
    machine_id: str = Field(min_length=3, max_length=12)
    symptom: str = Field(min_length=3, max_length=200)
    reported_by: str = Field(min_length=1, max_length=64)
    observed_at: str = Field(min_length=1, max_length=40)


class TicketIn(BaseModel):
    machine_id: str | None = Field(default=None, max_length=12)
    title: str = Field(min_length=3, max_length=120)
    description: str = Field(default="", max_length=1000)
    reported_by: str = Field(min_length=1, max_length=64)


class HandoffIn(BaseModel):
    reason: str = Field(min_length=1, max_length=300)
    machine_id: str | None = None
    urgency: str = Field(pattern="^(normal|urgent)$")
    session_id: str = Field(min_length=1, max_length=64)
    user_id: str = Field(min_length=1, max_length=64)


class MockStore:
    def __init__(self, seed: dict[str, Any]):
        self._lock = threading.Lock()
        self.machines = {m["machine_id"]: dict(m) for m in seed["machines"]}
        self.stock = {s["item_code"]: dict(s) for s in seed["stock"]}
        self.records: dict[str, dict[str, Any]] = {}
        self.handoffs: dict[str, dict[str, Any]] = {}
        self.by_key: dict[str, str] = {}
        for fault in seed["faults"]:
            self.records[fault["fault_id"]] = {"record_id": fault["fault_id"], "kind": "fault", **fault}
        for ticket in seed.get("open_tickets", []):
            self.records[ticket["ticket_id"]] = {"record_id": ticket["ticket_id"], "kind": "ticket", **ticket}
        self._seq = {"fault": 20417, "ticket": 88213, "handoff": 1042}

    def _next(self, kind: str) -> str:
        current = self._seq[kind]
        self._seq[kind] = current + 1
        prefix = {"fault": "FLT", "ticket": "TKT", "handoff": "HND"}[kind]
        return f"{prefix}-{current}"

    def _create_record(self, kind: str, body: dict, key: str | None) -> dict:
        with self._lock:
            if key and key in self.by_key:
                return self.records[self.by_key[key]]
            record_id = self._next(kind)
            record = {"record_id": record_id, "kind": kind, "status": "open", **body}
            self.records[record_id] = record
            if key:
                self.by_key[key] = record_id
            return record


def build_mock_router(store: MockStore) -> APIRouter:
    router = APIRouter(prefix="/v1", tags=["mock-backend"])

    @router.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @router.get("/machines/{machine_id}")
    def get_machine(machine_id: str) -> dict:
        machine = store.machines.get(machine_id.upper())
        if machine is None:
            raise HTTPException(status_code=404, detail="machine not found")
        return machine

    @router.get("/faults")
    def list_faults() -> list[dict]:
        return [r for r in store.records.values() if r["kind"] == "fault"]

    @router.post("/faults")
    def create_fault(body: FaultIn, idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")) -> dict:
        if not MACHINE_RE.match(body.machine_id.upper()) or body.machine_id.upper() not in store.machines:
            raise HTTPException(status_code=422, detail="unknown machine")
        record = store._create_record("fault", body.model_dump() | {"machine_id": body.machine_id.upper()}, idempotency_key)
        return {"fault_id": record["record_id"], "status": record["status"]}

    @router.post("/tickets")
    def create_ticket(body: TicketIn, idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")) -> dict:
        record = store._create_record("ticket", body.model_dump(), idempotency_key)
        return {"ticket_id": record["record_id"], "status": record["status"]}

    @router.post("/records/{record_id}/cancel")
    def cancel_record(record_id: str) -> dict:
        with store._lock:
            record = store.records.get(record_id)
            if record is None:
                raise HTTPException(status_code=404, detail="record not found")
            record["status"] = "cancelled"
            return {"record_id": record_id, "status": "cancelled"}

    @router.get("/records/by-key/{key}")
    def record_by_key(key: str) -> dict:
        record_id = store.by_key.get(key)
        if record_id is None:
            raise HTTPException(status_code=404, detail="no record for key")
        record = store.records[record_id]
        return {"record_id": record_id, "status": record["status"]}

    @router.get("/records/{record_id}")
    def get_record(record_id: str) -> dict:
        record = store.records.get(record_id)
        if record is None:
            raise HTTPException(status_code=404, detail="record not found")
        return {"record_id": record_id, "status": record["status"]}

    @router.post("/handoffs")
    def create_handoff(body: HandoffIn) -> dict:
        with store._lock:
            handoff_id = store._next("handoff")
            store.handoffs[handoff_id] = body.model_dump()
        return {"handoff_id": handoff_id, "status": "notified"}

    @router.get("/stock/{item_code}")
    def get_stock(item_code: str) -> dict:
        item = store.stock.get(item_code.upper())
        if item is None:
            raise HTTPException(status_code=404, detail="item not found")
        return item

    return router


def load_seed(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
