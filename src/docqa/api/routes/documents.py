"""
Endpoints de gestión de documentos: ingesta, listado, imagen de página, borrado.
"""
from __future__ import annotations

import io
import time
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import Response

from docqa.api.deps import IngestDep, JobStoreDep, StructuredIngestDep
from docqa.api.jobs import JobStore
from docqa.api.schemas import (
    DeleteResponse,
    DocumentSchema,
    FileIngestResultSchema,
    IngestResultSchema,
    JobAcceptedResponse,
    JobStatusResponse,
    PathIngestRequest,
)
from docqa.config import settings
from docqa.kernel.model import IngestResult
from docqa.pipeline.ingest import IngestPipeline

router = APIRouter(prefix="/documents", tags=["documents"])


def _to_schema(result: IngestResult) -> IngestResultSchema:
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


async def _run_upload(
    job_id: str,
    job_store: JobStore,
    ingest: IngestPipeline,
    files: list[tuple[bytes, str, str | None]],
) -> None:
    await job_store.set_running(job_id)
    try:
        result = await ingest.execute_upload(files)
        await job_store.set_done(job_id, _to_schema(result))
    except Exception as exc:
        await job_store.set_failed(job_id, str(exc))


async def _run_structured_upload(
    job_id: str,
    job_store: JobStore,
    structured_ingest,
    saved_paths: list[tuple[str, str]],  # [(file_path, doc_id), ...]
) -> None:
    import time
    from docqa.kernel.model import FileIngestResult, IngestResult
    await job_store.set_running(job_id)
    t0 = time.monotonic()
    result = IngestResult()
    try:
        for file_path, doc_id in saved_paths:
            try:
                pages = await structured_ingest.execute_async(file_path, doc_id)
                result.files.append(FileIngestResult(pdf_path=file_path, doc_id=doc_id, pages_ingested=pages))
                result.total_pages += pages
            except Exception as exc:
                result.files.append(FileIngestResult(pdf_path=file_path, doc_id=doc_id, pages_ingested=0, error=str(exc)))
        result.duration_s = time.monotonic() - t0
        await job_store.set_done(job_id, _to_schema(result))
    except Exception as exc:
        await job_store.set_failed(job_id, str(exc))


async def _run_many(
    job_id: str,
    job_store: JobStore,
    ingest: IngestPipeline,
    pdf_paths: list[tuple[str, str | None]],
) -> None:
    await job_store.set_running(job_id)
    try:
        result = await ingest.execute_many(pdf_paths)
        await job_store.set_done(job_id, _to_schema(result))
    except Exception as exc:
        await job_store.set_failed(job_id, str(exc))


# ------------------------------------------------------------------ #
# GET /documents                                                       #
# ------------------------------------------------------------------ #

@router.get("", response_model=list[DocumentSchema], summary="Listar documentos ingestados")
async def list_documents(request: Request) -> list[DocumentSchema]:
    docs = request.app.state.store.list_documents()
    return [DocumentSchema(**d) for d in docs]


# ------------------------------------------------------------------ #
# GET /documents/{doc_id}/pages/{page_num}/image                      #
# ------------------------------------------------------------------ #

@router.get(
    "/{doc_id}/pages/{page_num}/heatmap",
    summary="Heatmap de similitud patch-query (ColPali MaxSim)",
)
async def page_heatmap(
    doc_id: str,
    page_num: int,
    request: Request,
    q: str = Query(..., description="Query para calcular similitud"),
) -> dict:
    import math
    import numpy as np

    store = request.app.state.store
    embedder = request.app.state.embedder

    # 1. Patch embeddings de la página almacenados como bit(128)[]
    patch_bits: list = store.get_page_embeddings(doc_id, page_num)
    if not patch_bits:
        raise HTTPException(status_code=404, detail="Página no encontrada o sin embeddings")

    # 2. Query en float (multi-vector): [n_query_tokens, dim]
    with request.app.state.gpu_lock:
        query_vecs = embedder.embed_query(q)  # list[list[float]]

    # Descartar tokens iniciales (BOS / prefijo de instrucción) — típicamente el primer 15%
    # tienen scores muy uniformes sobre todos los patches y añaden ruido al heatmap.
    n_skip = max(1, len(query_vecs) // 7)
    query_np = np.array(query_vecs[n_skip:], dtype=np.float32)  # [T, D]

    # 3. Convertir bits a ±1: bit='1' → +1, bit='0' → -1
    # Esto es la aproximación correcta del cosine similarity real de ColPali:
    #   dot(q_float, patch_pm1) ≈ dot(q_float, patch_float) * (dim / ||patch||)
    def _bits_to_pm1(b) -> np.ndarray:
        s = str(b)
        return np.array([1.0 if c == "1" else -1.0 for c in s], dtype=np.float32)

    patch_matrix = np.stack([_bits_to_pm1(p) for p in patch_bits])  # [N_patches, D]

    # 4. Similitud: [T, D] @ [D, N] → [T, N], luego max por token de query → [N]
    sim = query_np @ patch_matrix.T  # [T, N_patches]
    patch_scores = sim.max(axis=0)   # MaxSim: para cada patch, el token de query más relevante

    # 5. Suavizado con percentil para evitar que outliers aplasten el resto
    p_low  = float(np.percentile(patch_scores, 20))
    p_high = float(np.percentile(patch_scores, 98))
    rng = p_high - p_low if p_high > p_low else 1.0
    scores_norm = [float(np.clip((s - p_low) / rng, 0.0, 1.0)) for s in patch_scores]

    # 6. Grid H×W: ColQwen2 usa patches de 28px; aspect ratio real de la página
    n = len(scores_norm)
    grid_w = max(1, round(math.sqrt(n / math.sqrt(2))))
    grid_h = max(1, math.ceil(n / grid_w))

    return {"scores": scores_norm, "grid_h": grid_h, "grid_w": grid_w, "n_patches": n}


@router.get(
    "/{doc_id}/pages/{page_num}/image",
    response_class=Response,
    summary="Imagen de una página de un documento",
)
async def page_image(doc_id: str, page_num: int, request: Request) -> Response:
    from pdf2image import convert_from_bytes

    # Buscar el filename del doc: primero en el índice visual, luego en el de chunks
    # (auditoría) — así "ver" funciona también para documentos solo-texto.
    docs = request.app.state.store.list_documents()
    doc = next((d for d in docs if d["doc_id"] == doc_id), None)
    if doc is None:
        chunk_docs = request.app.state.chunk_store.list_documents()
        doc = next((d for d in chunk_docs if d["doc_id"] == doc_id), None)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"doc_id '{doc_id}' no encontrado")

    pdf_path = Path(settings.docs_path) / doc["filename"]
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail=f"Fichero no encontrado en disco: {doc['filename']}")

    data = pdf_path.read_bytes()
    imgs = convert_from_bytes(data, first_page=page_num, last_page=page_num, fmt="jpeg")
    if not imgs:
        raise HTTPException(status_code=404, detail=f"Página {page_num} no encontrada")

    buf = io.BytesIO()
    imgs[0].save(buf, format="JPEG", quality=85)
    return Response(content=buf.getvalue(), media_type="image/jpeg")


# ------------------------------------------------------------------ #
# POST /documents/upload                                               #
# ------------------------------------------------------------------ #

@router.post(
    "/upload",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobAcceptedResponse,
    summary="Subir PDFs e iniciar ingesta en background",
)
async def upload_documents(
    files: list[UploadFile],
    background_tasks: BackgroundTasks,
    ingest: IngestDep,
    structured_ingest: StructuredIngestDep,
    job_store: JobStoreDep,
    structured: bool = Query(False, description="Usar ingesta estructurada (HiSemRAG + Anthropic)"),
) -> JobAcceptedResponse:
    if not files:
        raise HTTPException(status_code=422, detail="Se debe subir al menos un fichero.")

    docs_path = Path(settings.docs_path)
    docs_path.mkdir(parents=True, exist_ok=True)

    upload_files: list[tuple[bytes, str, str | None]] = []
    saved_paths: list[tuple[str, str]] = []

    for upload in files:
        if not upload.filename or not upload.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=422, detail=f"'{upload.filename}' no es un PDF.")
        content = await upload.read()
        filename = Path(upload.filename).name  # strip any accidental path prefix
        doc_id = Path(filename).stem
        dest = docs_path / filename
        # Retry con backoff: en Windows, Defender u otros procesos pueden tener
        # el fichero abierto brevemente justo después de escribirlo.
        for attempt in range(4):
            try:
                dest.write_bytes(content)
                break
            except PermissionError:
                if attempt == 3:
                    raise HTTPException(
                        status_code=409,
                        detail=f"No se puede escribir '{filename}': fichero en uso por otro proceso.",
                    )
                time.sleep(0.3 * (attempt + 1))
        upload_files.append((content, upload.filename, doc_id))
        saved_paths.append((str(dest), doc_id))

    job = await job_store.create()
    if structured:
        background_tasks.add_task(_run_structured_upload, job.job_id, job_store, structured_ingest, saved_paths)
    else:
        background_tasks.add_task(_run_upload, job.job_id, job_store, ingest, upload_files)
    return JobAcceptedResponse(job_id=job.job_id)


# ------------------------------------------------------------------ #
# POST /documents/path                                                 #
# ------------------------------------------------------------------ #

@router.post(
    "/path",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobAcceptedResponse,
    summary="Ingestar PDFs desde rutas del servidor",
)
async def ingest_from_path(
    body: PathIngestRequest,
    background_tasks: BackgroundTasks,
    ingest: IngestDep,
    job_store: JobStoreDep,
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

    job = await job_store.create()
    background_tasks.add_task(_run_many, job.job_id, job_store, ingest, pdf_paths)
    return JobAcceptedResponse(job_id=job.job_id)


# ------------------------------------------------------------------ #
# GET /documents/jobs/{job_id}                                         #
# ------------------------------------------------------------------ #

@router.get("/jobs/{job_id}", response_model=JobStatusResponse, summary="Estado de un job de ingesta")
async def get_job_status(job_id: str, job_store: JobStoreDep) -> JobStatusResponse:
    job = await job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' no encontrado.")
    return JobStatusResponse(
        job_id=job.job_id,
        status=job.status,
        created_at=job.created_at,
        finished_at=job.finished_at,
        result=job.result,
        error=job.error,
        steps=job.progress.snapshot() if job.progress else [],
    )


# ------------------------------------------------------------------ #
# DELETE /documents/{doc_id}                                           #
# ------------------------------------------------------------------ #

@router.delete("/{doc_id}", response_model=DeleteResponse, summary="Eliminar documento de la BD vectorial")
async def delete_document(doc_id: str, ingest: IngestDep) -> DeleteResponse:
    await ingest.delete_document(doc_id)
    return DeleteResponse(doc_id=doc_id)
