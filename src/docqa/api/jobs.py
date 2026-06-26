"""
In-memory job store para tracking de ingesta en background.

Thread safety: asyncio.Lock protege todas las mutaciones.
Como todos los callers son coroutines en el mismo event loop,
asyncio.Lock es suficiente — no se necesita threading.Lock.
"""
from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from docqa.api.progress import ProgressTracker
from docqa.api.schemas import IngestResultSchema, JobStatus


@dataclass
class Job:
    job_id: str
    status: JobStatus
    created_at: datetime
    finished_at: datetime | None = None
    result: IngestResultSchema | None = None
    error: str | None = None
    progress: "ProgressTracker | None" = None  # per-step ingest progress


class JobStore:
    """Registro de jobs async-safe respaldado por un dict en memoria."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = asyncio.Lock()

    async def create(self) -> Job:
        """Crea un nuevo job en estado QUEUED y lo devuelve."""
        job = Job(
            job_id=str(uuid.uuid4()),
            status=JobStatus.QUEUED,
            created_at=datetime.now(tz=timezone.utc),
        )
        async with self._lock:
            self._jobs[job.job_id] = job
        return job

    async def get(self, job_id: str) -> Job | None:
        async with self._lock:
            return self._jobs.get(job_id)

    async def attach_progress(self, job_id: str, tracker: "ProgressTracker") -> None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.progress = tracker

    async def set_running(self, job_id: str) -> None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.status = JobStatus.RUNNING

    async def set_done(self, job_id: str, result: IngestResultSchema) -> None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.status = JobStatus.DONE
                job.finished_at = datetime.now(tz=timezone.utc)
                job.result = result

    async def set_failed(self, job_id: str, error: str) -> None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.status = JobStatus.FAILED
                job.finished_at = datetime.now(tz=timezone.utc)
                job.error = error
