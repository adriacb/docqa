"""
Pydantic v2 schemas para la API de DocQA.
"""
from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class HealthResponse(BaseModel):
    status: str = "ok"
    model: str


# ------------------------------------------------------------------ #
# Ingesta                                                              #
# ------------------------------------------------------------------ #

class PathIngestRequest(BaseModel):
    pdf_paths: list[str] = Field(min_length=1)
    doc_ids: list[str] | None = None


class JobAcceptedResponse(BaseModel):
    job_id: str
    status: JobStatus = JobStatus.QUEUED


class FileIngestResultSchema(BaseModel):
    pdf_path: str
    doc_id: str
    pages_ingested: int
    error: str | None = None


class IngestResultSchema(BaseModel):
    files: list[FileIngestResultSchema]
    total_pages: int
    duration_s: float
    has_errors: bool


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    created_at: datetime
    finished_at: datetime | None = None
    result: IngestResultSchema | None = None
    error: str | None = None


# ------------------------------------------------------------------ #
# Documents                                                            #
# ------------------------------------------------------------------ #

class DocumentSchema(BaseModel):
    doc_id: str
    filename: str
    page_count: int


class DeleteResponse(BaseModel):
    doc_id: str
    deleted: bool = True


# ------------------------------------------------------------------ #
# Search                                                               #
# ------------------------------------------------------------------ #

class SearchResultSchema(BaseModel):
    doc_id: str
    filename: str
    page_num: int
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
