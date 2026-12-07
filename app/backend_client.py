"""Client for the backend (mock today, real ERP/CMMS later).

Error taxonomy matters for writes:
  BackendRejected  - the backend definitively did not write (4xx, or connect failure)
  BackendTimeout   - outcome unknown: the write may have landed. Never auto-retry.
  BackendError     - other failure (5xx). Treated as unknown for writes.
"""

from __future__ import annotations

from typing import Any

import httpx


class BackendError(Exception):
    pass


class BackendRejected(BackendError):
    """Definitive: nothing was written."""


class BackendTimeout(BackendError):
    """Unknown outcome."""


class BackendClient:
    def __init__(self, base_url: str, timeout: float, transport: httpx.AsyncBaseTransport | None = None):
        self._client = httpx.AsyncClient(
            base_url=base_url, timeout=timeout, transport=transport, headers={"Accept": "application/json"}
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _request(self, method: str, path: str, *, json: dict | None = None,
                       headers: dict[str, str] | None = None, write: bool = False) -> Any:
        try:
            response = await self._client.request(method, path, json=json, headers=headers)
        except httpx.TimeoutException as exc:
            raise BackendTimeout(str(exc)) from exc
        except httpx.ConnectError as exc:
            raise BackendRejected(f"connect failed: {exc}") from exc
        except httpx.HTTPError as exc:
            raise BackendError(str(exc)) from exc
        if response.status_code == 404:
            return None
        if 400 <= response.status_code < 500:
            raise BackendRejected(f"{response.status_code}: {response.text[:200]}")
        if response.status_code >= 500:
            raise BackendError(f"{response.status_code} from backend")
        return response.json()

    async def get_machine(self, machine_id: str) -> dict | None:
        return await self._request("GET", f"/v1/machines/{machine_id}")

    async def list_open_faults(self, machine_id: str) -> list[dict]:
        data = await self._request("GET", "/v1/faults", json=None, headers=None) or []
        return [f for f in data if f.get("machine_id") == machine_id and f.get("status") == "open"]

    async def create_fault(self, body: dict, idempotency_key: str) -> dict:
        return await self._request("POST", "/v1/faults", json=body,
                                   headers={"Idempotency-Key": idempotency_key}, write=True)

    async def create_ticket(self, body: dict, idempotency_key: str) -> dict:
        return await self._request("POST", "/v1/tickets", json=body,
                                   headers={"Idempotency-Key": idempotency_key}, write=True)

    async def cancel_record(self, record_id: str) -> dict:
        return await self._request("POST", f"/v1/records/{record_id}/cancel", write=True)

    async def get_record(self, record_id: str) -> dict | None:
        return await self._request("GET", f"/v1/records/{record_id}")

    async def find_by_idempotency_key(self, key: str) -> dict | None:
        return await self._request("GET", f"/v1/records/by-key/{key}")

    async def create_handoff(self, body: dict) -> dict:
        return await self._request("POST", "/v1/handoffs", json=body, write=True)
