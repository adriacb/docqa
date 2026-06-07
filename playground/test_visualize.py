"""
Playground: visualización espacial del corpus (SpatialRAGPipeline).

Uso:
    # Entrenar y guardar el mapa:
    uv run python playground/test_visualize.py

    # Cargar mapa ya entrenado y proyectar una query:
    uv run python playground/test_visualize.py --skip-fit --query "psychological warfare"

    # Guardar artefactos con prefijo personalizado:
    uv run python playground/test_visualize.py --save-prefix models/rag_vis
"""

import argparse
import sys

from loguru import logger


def main() -> None:
    parser = argparse.ArgumentParser(description="SpatialRAGPipeline playground")
    parser.add_argument("--skip-fit", action="store_true", help="Carga artefactos ya entrenados")
    parser.add_argument("--query", default=None, help="Query para proyectar en tiempo real")
    parser.add_argument("--save-prefix", default="rag_vis", help="Prefijo para guardar/cargar artefactos")
    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument("--n-neighbors", type=int, default=15)
    args = parser.parse_args()

    from docqa.adapters.stores.qdrant import QdrantVectorStore
    from docqa.pipeline.visualize import SpatialRAGPipeline

    store = QdrantVectorStore()
    pipeline = SpatialRAGPipeline(
        pca_components=args.pca_components,
        n_neighbors=args.n_neighbors,
    )

    # ------------------------------------------------------------------ #
    # Fit                                                                  #
    # ------------------------------------------------------------------ #
    if not args.skip_fit:
        logger.info("Iniciando fit sobre el corpus completo…")
        result = pipeline.fit(store)

        coords = result["coords"]
        clusters = result["clusters"]
        ids = result["ids"]

        import numpy as np
        n_clusters = len(np.unique(clusters))
        logger.info("{} páginas → {} clústeres Leiden", len(ids), n_clusters)

        print("\n--- Resumen del espacio ---")
        print(f"  Páginas indexadas : {len(ids)}")
        print(f"  Clústeres Leiden  : {n_clusters}")
        print(f"  Coordenadas shape : {coords.shape}")

        print("\n--- Muestra (primeras 5 páginas) ---")
        for i in range(min(5, len(ids))):
            print(f"  {ids[i]:40s}  cluster={clusters[i]}  xyz={coords[i].round(3)}")

        pipeline.save(args.save_prefix)
        logger.info("Artefactos guardados en '{}_*'", args.save_prefix)
    else:
        logger.info("Cargando artefactos desde '{}_*'…", args.save_prefix)
        try:
            pipeline.load(args.save_prefix)
        except FileNotFoundError:
            logger.error("No se encontraron artefactos. Ejecuta sin --skip-fit primero.")
            sys.exit(1)

    # ------------------------------------------------------------------ #
    # Proyección de query en tiempo real                                   #
    # ------------------------------------------------------------------ #
    if args.query:
        from docqa.adapters.embedders.colqwen2 import ColQwen2Embedder

        logger.info("Cargando ColQwen2 para embedding de query…")
        embedder = ColQwen2Embedder()
        query_vectors = embedder.embed_query(args.query)
        embedder.unload_model()

        import time
        t0 = time.monotonic()
        coords_3d = pipeline.transform(query_vectors)
        latency_ms = (time.monotonic() - t0) * 1000

        print(f"\n--- Query: {args.query!r} ---")
        print(f"  Coordenadas 3D : {coords_3d[0].round(4)}")
        print(f"  Latencia       : {latency_ms:.2f} ms")


if __name__ == "__main__":
    main()
