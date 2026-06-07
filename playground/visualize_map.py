"""
Visualización interactiva del mapa semántico 3D.

Uso:
    uv run python playground/visualize_map.py
    uv run python playground/visualize_map.py --prefix rag_vis --port 8050
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
from loguru import logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualización 3D del corpus")
    parser.add_argument("--prefix", default="rag_vis", help="Prefijo de artefactos guardados")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()

    prefix = Path(args.prefix)
    coords   = np.load(f"{prefix}_coords.npy")
    clusters = np.load(f"{prefix}_clusters.npy")
    ids      = Path(f"{prefix}_ids.txt").read_text(encoding="utf-8").splitlines()

    # Enriquecemos con secciones desde Qdrant
    try:
        from docqa.adapters.stores.qdrant import QdrantVectorStore
        store = QdrantVectorStore()
        section_map: dict[str, str] = {}
        for _, offset in [(None, None)]:
            offset_cursor = None
            while True:
                points, offset_cursor = store._client.scroll(
                    collection_name=store._collection,
                    limit=500,
                    offset=offset_cursor,
                    with_vectors=False,
                    with_payload=True,
                )
                if not points:
                    break
                for p in points:
                    key = f"{p.payload['doc_id']}:{p.payload['page_num']}"
                    secs = p.payload.get("secciones", [])
                    section_map[key] = secs[-1] if secs else "—"
                if offset_cursor is None:
                    break
        secciones = [section_map.get(i, "—") for i in ids]
    except Exception as exc:
        logger.warning("No se pudieron cargar secciones desde Qdrant: {}", exc)
        secciones = ["—"] * len(ids)

    # Extraemos doc_id y page_num para el hover
    doc_ids   = [i.rsplit(":", 1)[0] for i in ids]
    page_nums = [i.rsplit(":", 1)[1] for i in ids]

    df = pd.DataFrame({
        "x": coords[:, 0],
        "y": coords[:, 1],
        "z": coords[:, 2] if coords.shape[1] > 2 else np.zeros(len(ids)),
        "cluster": clusters.astype(str),
        "id": ids,
        "doc_id": doc_ids,
        "página": page_nums,
        "sección": secciones,
    })

    fig = px.scatter_3d(
        df,
        x="x", y="y", z="z",
        color="cluster",
        hover_data={"doc_id": True, "página": True, "sección": True, "x": False, "y": False, "z": False},
        title="Mapa semántico del corpus",
        height=800,
    )
    fig.update_traces(marker=dict(size=5, opacity=0.85))
    fig.update_layout(legend_title_text="Clúster Leiden")

    logger.info("Abriendo visualización en http://localhost:{}", args.port)
    fig.show()


if __name__ == "__main__":
    main()
