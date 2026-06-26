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


class IngestStepSchema(BaseModel):
    name: str
    status: str  # "running" | "done"
    elapsed_s: float = 0.0
    detail: str | None = None


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    created_at: datetime
    finished_at: datetime | None = None
    result: IngestResultSchema | None = None
    error: str | None = None
    steps: list[IngestStepSchema] = Field(default_factory=list)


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


# ------------------------------------------------------------------ #
# Stats                                                                #
# ------------------------------------------------------------------ #

class GpuStats(BaseModel):
    available: bool
    name: str | None = None
    vram_used_mb: float | None = None
    vram_total_mb: float | None = None
    vram_reserved_mb: float | None = None


class StatsResponse(BaseModel):
    doc_count: int
    page_count: int
    section_count: int
    embedder: str
    reranker: str
    gpu: GpuStats


# ------------------------------------------------------------------ #
# Experiments (Playground A/B + Benchmark)                            #
# ------------------------------------------------------------------ #

class ExperimentConfig(BaseModel):
    label: str
    use_reranker: bool = False
    use_router: bool = False
    use_context_exp: bool = True


class ExperimentRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    configs: list[ExperimentConfig] = Field(min_length=1, max_length=8)
    k: int = Field(5, ge=1, le=20)
    oversample: int = Field(15, ge=1, le=100)


class ExperimentRunResult(BaseModel):
    label: str
    config: ExperimentConfig
    results: list[SearchResultSchema]
    timings: dict[str, float] = Field(default_factory=dict)
    elapsed_ms: float
    error: str | None = None


class ExperimentResponse(BaseModel):
    query: str
    k: int
    runs: list[ExperimentRunResult]


# ------------------------------------------------------------------ #
# Audit pipeline (text/chunk path)                                    #
# ------------------------------------------------------------------ #

class AuditDocumentSchema(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int
    page_count: int
    section_count: int = 0


class ChunkResultSchema(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page_first: int
    page_last: int
    section_path: str
    score: float
    text_snippet: str = ""
    element_types: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AuditSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(8, ge=1, le=30)
    doc_id: str | None = None
    section_path: str | None = None
    use_bm25: bool = True


class AuditSearchResponse(BaseModel):
    query: str
    results: list[ChunkResultSchema]
    timings: dict[str, float] = Field(default_factory=dict)


class AuditAnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(8, ge=1, le=30)
    doc_id: str | None = None


class AuditAnswerResponse(BaseModel):
    query: str
    answer: str
    sources: list[ChunkResultSchema] = Field(default_factory=list)
    timings: dict[str, float] = Field(default_factory=dict)


# ------------------------------------------------------------------ #
# Evaluation (golden-set metrics over all retrieval methods)         #
# ------------------------------------------------------------------ #

class EvalGoldenItem(BaseModel):
    id: str
    type: str
    doc_id: str
    question: str
    expected_pages: list[int] = Field(default_factory=list)
    expected_answer: str = ""
    notes: str | None = None
    section: str | None = None


class EvalQuestion(BaseModel):
    id: str
    doc_id: str
    question: str
    expected_pages: list[int] = Field(default_factory=list)
    type: str = "semantic"
    section: str | None = None
    expected_answer: str = ""


class EvalRunRequest(BaseModel):
    questions: list[EvalQuestion] = Field(min_length=1, max_length=200)
    methods: list[str] = Field(min_length=1)
    k: int = Field(5, ge=1, le=30)
    judge: bool = False


class EvalRetrievedItem(BaseModel):
    doc_id: str
    filename: str
    page: int
    page_last: int | None = None
    score: float
    section_path: str = ""
    text_snippet: str = ""
    kind: str = "chunk"  # chunk | page | section
    relevant: bool = False  # page ∈ expected_pages


class EvalMetrics(BaseModel):
    page_hit: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    mrr: float = 0.0


class EvalMethodResult(BaseModel):
    method: str
    items: list[EvalRetrievedItem] = Field(default_factory=list)
    metrics: EvalMetrics = Field(default_factory=EvalMetrics)
    elapsed_ms: float = 0.0
    verdict: str | None = None  # correct | partial | incorrect (QA judge)
    error: str | None = None


class EvalQuestionResult(BaseModel):
    id: str
    question: str
    doc_id: str
    type: str
    expected_pages: list[int] = Field(default_factory=list)
    per_method: dict[str, EvalMethodResult] = Field(default_factory=dict)


class EvalAggRow(BaseModel):
    page_hit: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    mrr: float = 0.0
    qa: float | None = None
    avg_latency_ms: float = 0.0
    n: int = 0


class EvalRunResponse(BaseModel):
    k: int
    methods: list[str]
    results: list[EvalQuestionResult] = Field(default_factory=list)
    aggregate: dict[str, EvalAggRow] = Field(default_factory=dict)
