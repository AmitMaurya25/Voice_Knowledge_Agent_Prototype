"""In-process metrics. Process-local and reset on restart. Export to Prometheus/OTel in production."""

from __future__ import annotations

import threading
from collections import Counter, defaultdict, deque


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return round(ordered[index], 1)


class Metrics:
    def __init__(self, window: int = 500):
        self._lock = threading.Lock()
        self._tool_ms: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self._ttfab_ms: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self.search_status: Counter = Counter()
        self.action_status: Counter = Counter()
        self.citation: Counter = Counter()

    def observe_tool(self, name: str, ms: float) -> None:
        with self._lock:
            self._tool_ms[name].append(ms)

    def observe_search(self, status: str, expanded: bool) -> None:
        with self._lock:
            self.search_status[status] += 1
            if expanded:
                self.search_status["expanded"] += 1

    def observe_action(self, status: str) -> None:
        with self._lock:
            self.action_status[status] += 1

    def observe_citation(self, ok: bool) -> None:
        with self._lock:
            self.citation["ok" if ok else "flagged"] += 1

    def observe_ttfab(self, kind: str, ms: float) -> None:
        with self._lock:
            self._ttfab_ms[kind].append(ms)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "tool_latency_ms": {
                    name: {"p50": _percentile(list(v), 50), "p95": _percentile(list(v), 95), "n": len(v)}
                    for name, v in self._tool_ms.items()
                },
                "ttfab_ms": {
                    kind: {"p50": _percentile(list(v), 50), "p95": _percentile(list(v), 95), "n": len(v)}
                    for kind, v in self._ttfab_ms.items()
                },
                "search_status": dict(self.search_status),
                "action_status": dict(self.action_status),
                "citation_check": dict(self.citation),
            }
