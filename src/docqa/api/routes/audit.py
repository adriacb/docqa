"""
Audit text/chunk pipeline endpoints (Phase 0).

Separate surface from /documents (visual MaxSim path):
    POST /audit/ingest    — ingest server-side PDFs into the chunk index (background job)
    POST /audit/search    — hybrid retrieval (dense + BM25 → RRF)
    POST /audit/answer     — retrieval + cited LLM answer
    GET  /audit/documents  — list docs in the chunk index
    DELETE /audit/{doc_id} — remove a doc's chunks

Ingest jobs are tracked by the shared JobStore; poll status at /documents/jobs/{id}.
"""
from __future__ import annotations

import time
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, UploadFile, status

from docqa.config import settings

from docqa.api.jobs import JobStore
from docqa.api.schemas import (
    AuditAnswerRequest,
    AuditAnswerResponse,
    AuditDocumentSchema,
    AuditSearchRequest,
    AuditSearchResponse,
    ChunkResultSchema,
    DeleteResponse,
    FileIngestResultSchema,
    IngestResultSchema,
    JobAcceptedResponse,
    PathIngestRequest,
)
from docqa.kernel.model import ChunkSearchResult, IngestResult
from docqa.pipeline.audit_ingest import AuditIngestPipeline

router = APIRouter(prefix="/audit", tags=["audit"])


def _to_chunk_schema(r: ChunkSearchResult) -> ChunkResultSchema:
    return ChunkResultSchema(
        chunk_id=r.chunk_id,
        doc_id=r.doc_id,
        filename=r.filename,
        page_first=r.page_first,
        page_last=r.page_last,
        section_path=r.section_path,
        score=r.score,
        text_snippet=r.text_snippet,
        element_types=r.element_types,
        metadata=r.metadata,
    )


def _to_ingest_schema(result: IngestResult) -> IngestResultSchema:
    return IngestResultSchema(
        files=[
            FileIngestResultSchema(
                pdf_path=f.pdf_path,
                doc_id=f.doc_id,
                pages_ingested=f.pages_ingested,
                error=f.error,
            )
            for f in result.files
        ],
        total_pages=result.total_pages,
        duration_s=result.duration_s,
        has_errors=result.has_errors,
    )


async def _run_ingest(
    job_id: str,
    job_store: JobStore,
    pipeline: AuditIngestPipeline,
    pdf_paths: list[tuple[str, str | None]],
) -> None:
    from docqa.api.progress import ProgressTracker

    tracker = ProgressTracker()
    await job_store.attach_progress(job_id, tracker)
    await job_store.set_running(job_id)
    try:
        result = await pipeline.execute_many(pdf_paths, progress=tracker)
        await job_store.set_done(job_id, _to_ingest_schema(result))
    except Exception as exc:  # noqa: BLE001
        await job_store.set_failed(job_id, str(exc))


# ------------------------------------------------------------------ #
# POST /audit/ingest                                                  #
# ------------------------------------------------------------------ #

@router.post(
    "/upload",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobAcceptedResponse,
    summary="Subir PDFs e ingestarlos en el índice de chunks (texto + escaneados)",
)
async def upload_audit(
    files: list[UploadFile],
    background_tasks: BackgroundTasks,
    request: Request,
) -> JobAcceptedResponse:
    if not files:
        raise HTTPException(status_code=422, detail="Se debe subir al menos un fichero.")

    docs_path = Path(settings.docs_path)
    docs_path.mkdir(parents=True, exist_ok=True)
    pdf_paths: list[tuple[str, str | None]] = []

    for upload in files:
        if not upload.filename or not upload.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=422, detail=f"'{upload.filename}' no es un PDF.")
        content = await upload.read()
        filename = Path(upload.filename).name
        dest = docs_path / filename
        for attempt in range(4):  # Windows: retry si Defender tiene el fichero abierto
            try:
                dest.write_bytes(content)
                break
            except PermissionError:
                if attempt == 3:
                    raise HTTPException(
                        status_code=409,
                        detail=f"No se puede escribir '{filename}': fichero en uso.",
                    )
                time.sleep(0.3 * (attempt + 1))
        pdf_paths.append((str(dest), Path(filename).stem))

    job_store: JobStore = request.app.state.job_store
    job = await job_store.create()
    background_tasks.add_task(
        _run_ingest, job.job_id, job_store, request.app.state.audit_ingest, pdf_paths
    )
    return JobAcceptedResponse(job_id=job.job_id)


@router.post(
    "/ingest",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobAcceptedResponse,
    summary="Ingestar PDFs (rutas del servidor) en el índice de chunks",
)
async def ingest_audit(
    body: PathIngestRequest,
    background_tasks: BackgroundTasks,
    request: Request,
) -> JobAcceptedResponse:
    if body.doc_ids is not None and len(body.doc_ids) != len(body.pdf_paths):
        raise HTTPException(status_code=422, detail="doc_ids debe tener la misma longitud que pdf_paths.")
    for raw_path in body.pdf_paths:
        if not Path(raw_path).is_file():
            raise HTTPException(status_code=422, detail=f"Ruta no encontrada: '{raw_path}'")

    pdf_paths = [
        (p, body.doc_ids[i] if body.doc_ids else None)
        for i, p in enumerate(body.pdf_paths)
    ]
    job_store: JobStore = request.app.state.job_store
    job = await job_store.create()
    background_tasks.add_task(
        _run_ingest, job.job_id, job_store, request.app.state.audit_ingest, pdf_paths
    )
    return JobAcceptedResponse(job_id=job.job_id)


# ------------------------------------------------------------------ #
# POST /audit/search                                                  #
# ------------------------------------------------------------------ #

@router.post("/search", response_model=AuditSearchResponse, summary="Recuperación híbrida (dense + BM25)")
async def search_audit(body: AuditSearchRequest, request: Request) -> AuditSearchResponse:
    pipeline = request.app.state.audit_search
    results, timings = await pipeline.search(
        body.query,
        body.k,
        doc_id=body.doc_id,
        section_path=body.section_path,
        use_bm25=body.use_bm25,
    )
    return AuditSearchResponse(
        query=body.query,
        results=[_to_chunk_schema(r) for r in results],
        timings=timings,
    )


# ------------------------------------------------------------------ #
# POST /audit/answer                                                  #
# ------------------------------------------------------------------ #

@router.post("/answer", response_model=AuditAnswerResponse, summary="Respuesta citada sobre los chunks")
async def answer_audit(body: AuditAnswerRequest, request: Request) -> AuditAnswerResponse:
    pipeline = request.app.state.audit_search
    result = await pipeline.answer(body.query, body.k, doc_id=body.doc_id)
    return AuditAnswerResponse(
        query=body.query,
        answer=result.answer,
        sources=[_to_chunk_schema(r) for r in result.sources],
        timings=result.timings,
    )


# ------------------------------------------------------------------ #
# GET /audit/documents  ·  DELETE /audit/{doc_id}                     #
# ------------------------------------------------------------------ #

@router.get("/documents", response_model=list[AuditDocumentSchema], summary="Documentos en el índice de chunks")
async def list_audit_documents(request: Request) -> list[AuditDocumentSchema]:
    docs = request.app.state.chunk_store.list_documents()
    return [AuditDocumentSchema(**d) for d in docs]


@router.get(
    "/documents/{doc_id}/sections",
    response_model=list[str],
    summary="Rutas de sección (jerarquía) de un documento",
)
async def list_audit_sections(doc_id: str, request: Request) -> list[str]:
    return request.app.state.chunk_store.get_unique_sections(doc_id)


@router.delete("/{doc_id}", response_model=DeleteResponse, summary="Eliminar chunks de un documento")
async def delete_audit_document(doc_id: str, request: Request) -> DeleteResponse:
    await request.app.state.audit_ingest.delete_document(doc_id)
    return DeleteResponse(doc_id=doc_id)
