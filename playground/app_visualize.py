"""
Streamlit app: visualización semántica 3D en tiempo real del corpus HiSemRAG.

Lanzar:
    uv run streamlit run playground/app_visualize.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------------ #
# Constantes                                                           #
# ------------------------------------------------------------------ #
ARTIFACTS_PREFIX = "rag_vis"
CLUSTER_COLORS = [
    "#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
    "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52",
]


# ------------------------------------------------------------------ #
# Carga de recursos (cacheados entre reruns de Streamlit)             #
# ------------------------------------------------------------------ #

@st.cache_resource(show_spinner="Cargando ColQwen2…")
def load_embedder():
    from docqa.adapters.embedders.colqwen2 import ColQwen2Embedder
    return ColQwen2Embedder()


@st.cache_resource(show_spinner=False)
def load_store():
    from docqa.adapters.stores.pgvector import PgVectorStore
    return PgVectorStore()


def build_dataframe(coords: np.ndarray, clusters: np.ndarray, ids: list[str]) -> pd.DataFrame:
    """Construye el DataFrame enriquecido con secciones desde Qdrant."""
    store = load_store()
    section_map: dict[str, str] = {}
    rows = store._conn.execute(
        "SELECT doc_id, page_num, metadata -> 'secciones' AS secs FROM documents"
    ).fetchall()
    for row in rows:
        key = f"{row[0]}:{row[1]}"
        secs = row[2] if isinstance(row[2], list) else []
        section_map[key] = secs[-1] if secs else "—"

    return pd.DataFrame({
        "x": coords[:, 0],
        "y": coords[:, 1],
        "z": coords[:, 2] if coords.shape[1] > 2 else np.zeros(len(ids)),
        "cluster": clusters.astype(str),
        "doc_id": [i.rsplit(":", 1)[0] for i in ids],
        "página": [i.rsplit(":", 1)[1] for i in ids],
        "sección": [section_map.get(i, "—") for i in ids],
        "id": ids,
    })


def fit_pipeline() -> tuple[np.ndarray, np.ndarray, list[str]]:
    from docqa.pipeline.visualize import SpatialRAGPipeline
    store = load_store()
    pipeline = SpatialRAGPipeline()
    with st.spinner("Entrenando mapa semántico (PCA → Leiden → UMAP)…"):
        result = pipeline.fit(store)
    pipeline.save(ARTIFACTS_PREFIX)
    return result["coords"], result["clusters"], result["ids"]


def load_artifacts() -> tuple[np.ndarray, np.ndarray, list[str]]:
    prefix = Path(ARTIFACTS_PREFIX)
    coords   = np.load(f"{prefix}_coords.npy")
    clusters = np.load(f"{prefix}_clusters.npy")
    ids      = Path(f"{prefix}_ids.txt").read_text(encoding="utf-8").splitlines()
    return coords, clusters, ids


def artifacts_exist() -> bool:
    return Path(f"{ARTIFACTS_PREFIX}_coords.npy").exists()


# ------------------------------------------------------------------ #
# Figura Plotly                                                        #
# ------------------------------------------------------------------ #

def make_figure(df: pd.DataFrame, query_point: np.ndarray | None = None) -> go.Figure:
    fig = go.Figure()
    unique_clusters = sorted(df["cluster"].unique(), key=int)

    for i, cl in enumerate(unique_clusters):
        mask = df["cluster"] == cl
        sub = df[mask]
        color = CLUSTER_COLORS[int(cl) % len(CLUSTER_COLORS)]
        fig.add_trace(go.Scatter3d(
            x=sub["x"], y=sub["y"], z=sub["z"],
            mode="markers",
            name=f"Clúster {cl}",
            marker=dict(size=6, color=color, opacity=0.85),
            customdata=np.stack([sub["doc_id"], sub["página"], sub["sección"]], axis=1),
            hovertemplate=(
                "<b>%{customdata[0]}</b> pág.%{customdata[1]}<br>"
                "%{customdata[2]}<extra></extra>"
            ),
        ))

    if query_point is not None:
        z = query_point[0, 2] if query_point.shape[1] > 2 else 0.0
        fig.add_trace(go.Scatter3d(
            x=[query_point[0, 0]],
            y=[query_point[0, 1]],
            z=[z],
            mode="markers+text",
            name="Query",
            text=["▶ query"],
            textposition="top center",
            marker=dict(size=10, color="red", symbol="diamond", opacity=1.0),
            hovertemplate="<b>Query</b><extra></extra>",
        ))

    fig.update_layout(
        height=680,
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(title="Clúster Leiden"),
        scene=dict(
            xaxis_title="UMAP-1",
            yaxis_title="UMAP-2",
            zaxis_title="UMAP-3",
        ),
    )
    return fig


# ------------------------------------------------------------------ #
# App                                                                  #
# ------------------------------------------------------------------ #

st.set_page_config(page_title="HiSemRAG — Mapa semántico", layout="wide")
st.title("🗺️ Mapa semántico del corpus")

# Sidebar
with st.sidebar:
    st.header("Controles")

    if st.button("🔄 Recomputar mapa", width="stretch"):
        if "df" in st.session_state:
            del st.session_state["df"]
        if "query_point" in st.session_state:
            del st.session_state["query_point"]
        try:
            coords, clusters, ids = fit_pipeline()
            st.session_state["df"] = build_dataframe(coords, clusters, ids)
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

    st.divider()
    st.subheader("Proyectar query")
    query_text = st.text_input("Texto de búsqueda", placeholder="psychological warfare…")
    if st.button("📍 Proyectar", width="stretch", disabled=not query_text):
        with st.spinner("Embebiendo query con ColQwen2…"):
            embedder = load_embedder()
            qvecs = embedder.embed_query(query_text)

        if artifacts_exist():
            from docqa.pipeline.visualize import SpatialRAGPipeline
            pipeline = SpatialRAGPipeline()
            pipeline.load(ARTIFACTS_PREFIX)
            st.session_state["query_point"] = pipeline.transform(qvecs)
        st.rerun()

    if "query_point" in st.session_state and st.button("✖ Limpiar query"):
        del st.session_state["query_point"]
        st.rerun()

    st.divider()
    st.caption(f"Artefactos: `{ARTIFACTS_PREFIX}_*`")


# Carga inicial
if "df" not in st.session_state:
    if artifacts_exist():
        coords, clusters, ids = load_artifacts()
        st.session_state["df"] = build_dataframe(coords, clusters, ids)
    else:
        st.info("No hay artefactos. Pulsa **Recomputar mapa** para entrenar.")
        st.stop()

df = st.session_state["df"]
query_point: np.ndarray | None = st.session_state.get("query_point")

# Métricas
col1, col2, col3 = st.columns(3)
col1.metric("Páginas", len(df))
col2.metric("Clústeres Leiden", df["cluster"].nunique())
col3.metric("Documentos", df["doc_id"].nunique())

# Gráfico
fig = make_figure(df, query_point)
st.plotly_chart(fig, width="stretch")

# Tabla de detalle
with st.expander("📋 Tabla de páginas"):
    st.dataframe(
        df[["doc_id", "página", "cluster", "sección"]].sort_values(["cluster", "doc_id", "página"]),
        width="stretch",
        hide_index=True,
    )
