"""
Endpoint de búsqueda semántica con ablation toggles via query params.
"""
from __future__ import annotations

from fastapi import APIRouter, Query

from docqa.api.deps import SearchPipelineDep
from docqa.api.schemas import SearchResultSchema

router = APIRouter(prefix="/search", tags=["search"])


@router.get(
    "",
    response_model=list[SearchResultSchema],
    summary="Búsqueda semántica con ablaciones opcionales",
)
async def search(
    q: str = Query(..., min_length=1, max_length=2000, description="Query de búsqueda"),
    pipeline: SearchPipelineDep = ...,
    k: int = Query(3, ge=1, le=50),
    oversample: int = Query(10, ge=1, le=100),
    use_reranker: bool = Query(False),
) -> list[SearchResultSchema]:
    fetch_k = oversample if use_reranker else k
    results = await pipeline.execute(q, fetch_k)
    display = results[:k] if not use_reranker else results
    return [
        SearchResultSchema(
            doc_id=r.doc_id,
            filename=r.filename,
            page_num=r.page_num,
            score=r.score,
            metadata=r.metadata,
        )
        for r in display
    ]
