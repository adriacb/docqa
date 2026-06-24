"""
Endpoint de estadísticas en vivo: documentos, páginas, secciones y estado de GPU.
Alimenta el widget de estado del sidebar del frontend.
"""
from __future__ import annotations

from fastapi import APIRouter, Request

from docqa.api.schemas import GpuStats, StatsResponse
from docqa.config import settings

router = APIRouter(prefix="/stats", tags=["meta"])


def _gpu_stats() -> GpuStats:
    try:
        import torch

        if not torch.cuda.is_available():
            return GpuStats(available=False)

        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        total = props.total_memory / (1024**2)
        reserved = torch.cuda.memory_reserved(idx) / (1024**2)
        allocated = torch.cuda.memory_allocated(idx) / (1024**2)
        return GpuStats(
            available=True,
            name=props.name,
            vram_used_mb=round(allocated, 1),
            vram_reserved_mb=round(reserved, 1),
            vram_total_mb=round(total, 1),
        )
    except Exception:
        return GpuStats(available=False)


@router.get("", response_model=StatsResponse, summary="Estadísticas del índice y la GPU")
async def get_stats(request: Request) -> StatsResponse:
    store = request.app.state.store

    docs = store.list_documents()
    page_count = sum(int(d.get("page_count", 0)) for d in docs)

    try:
        sections = store.get_unique_sections()
        section_count = len(sections)
    except Exception:
        section_count = 0

    reranker = getattr(request.app.state, "reranker", None)
    reranker_name = type(reranker).__name__ if reranker is not None else "—"

    return StatsResponse(
        doc_count=len(docs),
        page_count=page_count,
        section_count=section_count,
        embedder=settings.model_name,
        reranker=reranker_name,
        gpu=_gpu_stats(),
    )
