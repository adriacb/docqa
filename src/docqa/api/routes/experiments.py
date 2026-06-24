"""
Endpoint de experimentación: ejecuta una misma query contra varias
configuraciones del pipeline (ablaciones) en una sola llamada, devolviendo
resultados + timings por etapa para cada config.

Alimenta el Playground A/B y el Benchmark del frontend, evitando N round-trips
y dando timings reales por etapa (router/embed/search/expand/rerank).
"""
from __future__ import annotations

import time

from fastapi import APIRouter, Request

from docqa.api.schemas import (
    ExperimentConfig,
    ExperimentRequest,
    ExperimentResponse,
    ExperimentRunResult,
    SearchResultSchema,
)
from docqa.pipeline.search import SearchPipeline

router = APIRouter(prefix="/experiments", tags=["experiments"])


def _build_pipeline(request: Request, cfg: ExperimentConfig) -> SearchPipeline:
    reranker = request.app.state.reranker if cfg.use_reranker else None
    llm_client = request.app.state.llm_router if cfg.use_router else None
    return SearchPipeline(
        model=request.app.state.embedder,
        store=request.app.state.store,
        llm_client=llm_client,
        reranker=reranker,
        context_expansion=cfg.use_context_exp,
        gpu_lock=request.app.state.gpu_lock,
    )


@router.post("/run", response_model=ExperimentResponse, summary="Ejecutar query contra N configs")
async def run_experiment(body: ExperimentRequest, request: Request) -> ExperimentResponse:
    runs: list[ExperimentRunResult] = []

    for cfg in body.configs:
        fetch_k = body.oversample if cfg.use_reranker else body.k
        t0 = time.perf_counter()
        try:
            pipeline = _build_pipeline(request, cfg)
            results, timings = await pipeline.execute_timed(body.query, fetch_k)
            display = results[: body.k]
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            runs.append(
                ExperimentRunResult(
                    label=cfg.label,
                    config=cfg,
                    results=[
                        SearchResultSchema(
                            doc_id=r.doc_id,
                            filename=r.filename,
                            page_num=r.page_num,
                            score=r.score,
                            metadata=r.metadata,
                        )
                        for r in display
                    ],
                    timings=timings,
                    elapsed_ms=elapsed_ms,
                )
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            runs.append(
                ExperimentRunResult(
                    label=cfg.label,
                    config=cfg,
                    results=[],
                    timings={},
                    elapsed_ms=elapsed_ms,
                    error=str(exc),
                )
            )

    return ExperimentResponse(query=body.query, k=body.k, runs=runs)
