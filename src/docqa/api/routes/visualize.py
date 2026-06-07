"""
Rutas de visualización semántica.

POST /visualize/fit  — Entrena el mapa 3D (PCA → Leiden → UMAP) y persiste en DB.
GET  /visualize/coords — Devuelve coordenadas y clusters para renderizar el mapa.
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter
from loguru import logger

from docqa.api.deps import StoreDep

router = APIRouter(prefix="/visualize", tags=["visualize"])


@router.post("/fit", summary="Entrenar mapa semántico 3D")
async def fit_map(store: StoreDep) -> dict:
    """
    Entrena PCA → Leiden → UMAP sobre los embeddings del corpus
    y persiste las coordenadas 3D + clusters en PostgreSQL.
    """
    from docqa.pipeline.visualize import SpatialRAGPipeline

    def _fit() -> dict:
        pipeline = SpatialRAGPipeline()
        result = pipeline.fit(store)
        ids = result["ids"]
        coords = result["coords"]
        clusters = result["clusters"]

        # Persistir en DB
        store.save_viz(ids, coords, clusters)

        return {
            "pages": len(ids),
            "clusters": int(clusters.max()) + 1,
            "status": "ok",
        }

    result = await asyncio.to_thread(_fit)
    logger.info("Mapa semántico entrenado: {} páginas, {} clusters",
                result["pages"], result["clusters"])
    return result


@router.get("/coords", summary="Coordenadas del mapa semántico")
async def get_coords(store: StoreDep) -> dict:
    """
    Devuelve las coordenadas 3D y metadata de todas las páginas
    para renderizar el mapa semántico en el cliente.
    """
    data = store.get_viz_coords()

    if data is None:
        return {"status": "empty", "points": []}

    return {"status": "ok", "points": data}
