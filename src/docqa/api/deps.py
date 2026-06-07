"""
Proveedores de dependencias FastAPI.

Los singletons se guardan en app.state durante el lifespan.
Los pipelines de búsqueda se construyen aquí por-request combinando
los singletons según los flags de ablación que lleguen en la query.
"""
from __future__ import annotations

import threading
from typing import Annotated

from fastapi import Depends, Query, Request

from docqa.api.jobs import JobStore
from docqa.pipeline.ingest import IngestPipeline
from docqa.pipeline.search import SearchPipeline


def get_ingest(request: Request) -> IngestPipeline:
    return request.app.state.ingest


def get_structured_ingest(request: Request):
    return request.app.state.structured_ingest


def get_job_store(request: Request) -> JobStore:
    return request.app.state.job_store


def get_search_pipeline(
    request: Request,
    use_reranker: bool = Query(False, description="Activar Argus reranker"),
    use_router: bool = Query(False, description="Activar Self-Querying router"),
    use_context_exp: bool = Query(True, description="Activar context expansion"),
    k: int = Query(3, ge=1, le=50, description="Resultados finales"),
    oversample: int = Query(10, ge=1, le=100, description="Candidatos para reranker"),
) -> SearchPipeline:
    reranker = request.app.state.reranker if use_reranker else None
    llm_client = request.app.state.llm_router if use_router else None

    return SearchPipeline(
        model=request.app.state.embedder,
        store=request.app.state.store,
        llm_client=llm_client,
        reranker=reranker,
        context_expansion=use_context_exp,
        gpu_lock=request.app.state.gpu_lock,
    )


from typing import Any
IngestDep = Annotated[IngestPipeline, Depends(get_ingest)]
StructuredIngestDep = Annotated[Any, Depends(get_structured_ingest)]
JobStoreDep = Annotated[JobStore, Depends(get_job_store)]
SearchPipelineDep = Annotated[SearchPipeline, Depends(get_search_pipeline)]
