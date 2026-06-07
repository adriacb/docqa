"""
Prueba del ArgusReranker sobre la colección existente.

Flujo:
    1. ColQwen2 recupera top-(k * oversampling) candidatos via MaxSim en Qdrant.
    2. ArgusReranker reordena esos candidatos y devuelve los k mejores.
    3. Se imprime la comparación antes/después para ver el delta de scores.

Uso:
    uv run python playground/test_argus_reranker.py --query "tu pregunta"

Opciones:
    --query        Query de búsqueda (requerido)
    --top-k        Resultados finales a mostrar (default: 3)
    --oversample   Candidatos que pasa ColQwen2 al reranker (default: 10)
"""

import argparse
import asyncio
import sys
from pathlib import Path

from loguru import logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Test ArgusReranker")
    parser.add_argument("--query", required=True, help="Query de búsqueda")
    parser.add_argument("--top-k", type=int, default=3, help="Resultados finales (default: 3)")
    parser.add_argument(
        "--oversample",
        type=int,
        default=10,
        help="Candidatos enviados al reranker (default: 10)",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------ #
    # Construcción de dependencias                                         #
    # ------------------------------------------------------------------ #
    from docqa.adapters.embedders.colqwen2 import ColQwen2Embedder
    from docqa.adapters.loaders.pdf import PdfLoader
    from docqa.adapters.rerankers.argus import ArgusReranker
    from docqa.adapters.stores.qdrant import QdrantVectorStore
    from docqa.config import settings
    from docqa.pipeline.search import SearchPipeline

    if not settings.docs_path:
        logger.error("DOCS_PATH no está definido en el .env")
        sys.exit(1)

    store = QdrantVectorStore()
    store.ensure_collection()

    logger.info("Cargando ColQwen2…")
    embedder = ColQwen2Embedder()

    logger.info("Cargando ArgusReranker…")
    renderer = PdfLoader()
    reranker = ArgusReranker(renderer=renderer, docs_path=Path(settings.docs_path))

    # ------------------------------------------------------------------ #
    # Paso 1 — Recuperación sin reranker (baseline ColQwen2)              #
    # ------------------------------------------------------------------ #
    logger.info("=== Recuperación ColQwen2 (baseline, oversample={}) ===", args.oversample)
    baseline_pipeline = SearchPipeline(model=embedder, store=store)
    baseline_results = asyncio.run(baseline_pipeline.execute(args.query, k=args.oversample))

    print(f"\n--- ColQwen2 top-{args.oversample} (antes de reranking) ---")
    for i, r in enumerate(baseline_results, 1):
        print(f"  {i:2}. [{r.score:.4f}]  {r.filename}  pág.{r.page_num}")

    # ------------------------------------------------------------------ #
    # Paso 2 — Reranking con Argus                                        #
    # ------------------------------------------------------------------ #
    logger.info("=== Argus reranking (top-{}) ===", args.top_k)
    reranked = reranker.rerank(args.query, baseline_results, k=args.top_k)

    print(f"\n--- Argus top-{args.top_k} (después de reranking) ---")
    for i, r in enumerate(reranked, 1):
        print(f"  {i:2}. [{r.score:.4f}]  {r.filename}  pág.{r.page_num}")

    # ------------------------------------------------------------------ #
    # Paso 3 — Delta: qué cambió el reranker                             #
    # ------------------------------------------------------------------ #
    baseline_keys = [(r.filename, r.page_num) for r in baseline_results[: args.top_k]]
    reranked_keys = [(r.filename, r.page_num) for r in reranked]

    promoted = [k for k in reranked_keys if k not in baseline_keys]
    demoted = [k for k in baseline_keys if k not in reranked_keys]

    print("\n--- Delta (cambios introducidos por Argus) ---")
    if not promoted and not demoted:
        print("  Sin cambios de orden en el top-k.")
    for fname, pnum in promoted:
        print(f"  ↑ SUBIÓ   {fname}  pág.{pnum}")
    for fname, pnum in demoted:
        print(f"  ↓ BAJÓ    {fname}  pág.{pnum}")


if __name__ == "__main__":
    main()
