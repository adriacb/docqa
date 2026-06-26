"""
Thread-safe per-step progress for an ingest job.

The audit pipeline runs sync in a worker thread; this tracker lets it report
each step (triage, parse, structure, embed, …) with timing, while the async
job-status endpoint reads a snapshot without thread/async bridging.
"""
from __future__ import annotations

import threading
import time


class ProgressTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._steps: list[dict] = []
        self._t0: dict[str, float] = {}

    def start(self, name: str, detail: str | None = None) -> None:
        with self._lock:
            self._steps.append(
                {"name": name, "status": "running", "elapsed_s": 0.0, "detail": detail}
            )
            self._t0[name] = time.perf_counter()

    def done(self, name: str, detail: str | None = None) -> None:
        with self._lock:
            elapsed = round(time.perf_counter() - self._t0.get(name, time.perf_counter()), 2)
            for s in reversed(self._steps):
                if s["name"] == name and s["status"] == "running":
                    s["status"] = "done"
                    s["elapsed_s"] = elapsed
                    if detail is not None:
                        s["detail"] = detail
                    break

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [dict(s) for s in self._steps]
