"""
HiSemRAG — App integrada: Chat Q&A · Mapa 3D semántico · Vista previa de páginas.

Thin client: todo el trabajo pesado (embeddings, búsqueda, agente) ocurre en
la API FastAPI (puerto 8000). Streamlit solo hace HTTP calls y renderiza.

Lanzar:
    1. API:       uv run uvicorn docqa.api.app:app --host 0.0.0.0 --port 8000
    2. Streamlit: uv run streamlit run playground/app_hisemrag.py
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE = "http://localhost:8000"
CLUSTER_COLORS = [
    "#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
    "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52",
]


# ── Recursos cacheados (solo datos locales, NO modelos) ─────────────────────

@st.cache_data(show_spinner=False, ttl=300)
def load_corpus_df() -> pd.DataFrame | None:
    """Carga coordenadas 3D y clusters desde la API (PostgreSQL)."""
    try:
        resp = requests.get(f"{API_BASE}/visualize/coords", timeout=10)
        resp.raise_for_status()
    except requests.ConnectionError:
        return None

    data = resp.json()
    if data["status"] == "empty" or not data["points"]:
        return None

    points = data["points"]
    return pd.DataFrame({
        "x":       [p["x"] for p in points],
        "y":       [p["y"] for p in points],
        "z":       [p["z"] for p in points],
        "cluster": [str(p["cluster"]) for p in points],
        "doc_id":  [p["doc_id"] for p in points],
        "page_num":[p["page_num"] for p in points],
        "sección": [p["secciones"][-1] if p["secciones"] else "—" for p in points],
        "id":      [f"{p['doc_id']}:{p['page_num']}" for p in points],
    })


# ── Helpers ─────────────────────────────────────────────────────────────────

def make_figure(
    df: pd.DataFrame,
    highlighted: set[str] | None = None,
    query_point: np.ndarray | None = None,
) -> go.Figure:
    fig = go.Figure()
    dim = bool(highlighted)

    for cl in sorted(df["cluster"].unique(), key=int):
        sub = df[df["cluster"] == cl]
        pts = sub[~sub["id"].isin(highlighted)] if dim else sub
        if pts.empty:
            continue
        color = CLUSTER_COLORS[int(cl) % len(CLUSTER_COLORS)]
        fig.add_trace(go.Scatter3d(
            x=pts["x"], y=pts["y"], z=pts["z"],
            mode="markers",
            name=f"Clúster {cl}",
            marker=dict(size=4, color=color, opacity=0.2 if dim else 0.8),
            customdata=np.stack([pts["doc_id"], pts["page_num"], pts["sección"]], axis=1),
            hovertemplate="<b>%{customdata[0]}</b> p.%{customdata[1]}<br>%{customdata[2]}<extra></extra>",
        ))

    if dim and highlighted:
        hi = df[df["id"].isin(highlighted)]
        if not hi.empty:
            fig.add_trace(go.Scatter3d(
                x=hi["x"], y=hi["y"], z=hi["z"],
                mode="markers",
                name="★ Recuperadas",
                marker=dict(size=11, color="#FFD700", opacity=1.0,
                            line=dict(color="white", width=2)),
                customdata=np.stack([hi["doc_id"], hi["page_num"], hi["sección"]], axis=1),
                hovertemplate="★ <b>%{customdata[0]}</b> p.%{customdata[1]}<br>%{customdata[2]}<extra></extra>",
            ))

    if query_point is not None:
        qz = float(query_point[0, 2]) if query_point.shape[1] > 2 else 0.0
        fig.add_trace(go.Scatter3d(
            x=[float(query_point[0, 0])],
            y=[float(query_point[0, 1])],
            z=[qz],
            mode="markers+text",
            name="Query",
            text=["▶ query"],
            textposition="top center",
            marker=dict(size=10, color="red", symbol="diamond", opacity=1.0),
            hovertemplate="<b>Query</b><extra></extra>",
        ))

    fig.update_layout(
        height=530,
        margin=dict(l=0, r=0, t=30, b=0),
        legend=dict(title="Clúster Leiden"),
        scene=dict(xaxis_title="UMAP-1", yaxis_title="UMAP-2", zaxis_title="UMAP-3"),
    )
    return fig


def pdf_pages_to_jpeg(pdf_path: Path, page_nums: list[int]) -> dict[int, bytes]:
    import pdf2image
    from loguru import logger
    if not pdf_path.exists():
        logger.warning("PDF no encontrado: {}", pdf_path)
        return {}
    try:
        all_pages = pdf2image.convert_from_path(pdf_path, dpi=150)
    except Exception as exc:
        logger.error("pdf2image falló: {}", exc)
        return {}
    out: dict[int, bytes] = {}
    for pn in page_nums:
        if 1 <= pn <= len(all_pages):
            buf = io.BytesIO()
            all_pages[pn - 1].save(buf, format="JPEG", quality=85)
            out[pn] = buf.getvalue()
    return out


def run_query(
    question: str, pdf_path: Path, top_k: int
) -> tuple[str, list[str], list[int], dict[int, bytes], np.ndarray | None]:
    """Llama a la API REST para búsqueda, luego al agente para generar respuesta."""

    # 1. Búsqueda via API (el modelo corre en el servidor)
    resp = requests.post(
        f"{API_BASE}/search",
        json={"query": question, "k": top_k},
        timeout=30,
    )
    resp.raise_for_status()
    search_results = resp.json()

    if not search_results:
        return "No encontré páginas relevantes para esta pregunta.", [], [], {}, None

    result_ids = [f"{r['doc_id']}:{r['page_num']}" for r in search_results]
    page_nums  = sorted({r["page_num"] for r in search_results})
    images     = pdf_pages_to_jpeg(pdf_path, page_nums)

    # 2. Generar respuesta con Gemini usando las páginas encontradas
    from docqa.config import settings
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key)

    # Contexto de secciones encontradas
    sections_context = "\n".join(
        f"  - Página {r['page_num']} (score={r['score']:.3f}): "
        f"{r['metadata'].get('secciones', ['—'])[-1] if r['metadata'].get('secciones') else '—'}"
        for r in search_results
    )

    parts: list[types.Part] = [
        types.Part.from_text(
            text=(
                "Eres un asistente experto en análisis de documentos. "
                "Responde en el mismo idioma que la pregunta. "
                "Cita el número de página cuando sea relevante.\n\n"
                f"Secciones encontradas:\n{sections_context}\n\n"
                f"Pregunta: {question}\n"
            )
        )
    ]
    for pn, img_bytes in sorted(images.items()):
        parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))
        parts.append(types.Part.from_text(text=f"[Página {pn}]\n"))

    gemini_resp = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=parts,
    )
    answer = gemini_resp.text or "Gemini no devolvió respuesta."

    return answer, result_ids, page_nums, images, None


# ── App ─────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="HiSemRAG",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuración")

    pdf_input = st.text_input(
        "Ruta al PDF",
        value=r"C:\Users\Adri\Downloads\2026A09_Bases_personal_experto_Inteligencia_Artificial_y_Ciencia_de_datos (1).pdf",
        help="PDF indexado en PostgreSQL",
    )
    pdf_path = Path(pdf_input)

    top_k = st.slider("Páginas a recuperar (top-k)", min_value=1, max_value=10, value=3)

    st.divider()

    df_corpus = load_corpus_df()
    if df_corpus is not None:
        st.caption(f"📊 {len(df_corpus)} páginas · {df_corpus['cluster'].nunique()} clústeres")
    else:
        st.warning("Sin mapa semántico.\nEntrena con **app_visualize.py**.")

    if not pdf_path.exists():
        st.warning(f"PDF no encontrado:\n`{pdf_path.name}`")

    st.divider()

    if st.button("🗑️ Limpiar chat", width="stretch"):
        st.session_state.clear()
        st.rerun()

# ── Estado ───────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Layout ───────────────────────────────────────────────────────────────────
col_chat, col_viz = st.columns([0.42, 0.58], gap="large")

# ── Columna chat ─────────────────────────────────────────────────────────────
with col_chat:
    st.subheader("💬 Chat")

    chat_box = st.container(height=530)
    with chat_box:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("page_nums"):
                    st.caption(f"📄 Páginas: {msg['page_nums']}")

    if question := st.chat_input("Pregunta sobre el documento…"):
        st.session_state.messages.append({"role": "user", "content": question})

        with st.spinner("Buscando páginas y generando respuesta…"):
            try:
                answer, result_ids, page_nums, images, query_coords = run_query(
                    question, pdf_path, top_k
                )
            except Exception as exc:
                import traceback
                answer       = f"❌ {exc}"
                result_ids   = []
                page_nums    = []
                images       = {}
                query_coords = None
                st.error(f"**{exc}**\n\n```\n{traceback.format_exc()}\n```")

        st.session_state.messages.append({
            "role":     "assistant",
            "content":  answer,
            "page_nums": page_nums,
        })
        st.session_state["last_result_ids"]   = result_ids
        st.session_state["last_page_nums"]    = page_nums
        st.session_state["last_images"]       = images
        st.session_state["last_query_coords"] = query_coords
        st.rerun()

# ── Columna visualización ────────────────────────────────────────────────────
with col_viz:
    last_result_ids   = st.session_state.get("last_result_ids",   [])
    last_page_nums    = st.session_state.get("last_page_nums",    [])
    last_images       = st.session_state.get("last_images",       {})
    last_query_coords = st.session_state.get("last_query_coords")

    tab_map, tab_pages = st.tabs(["🗺️ Mapa semántico", "📄 Páginas recuperadas"])

    with tab_map:
        if df_corpus is not None:
            fig = make_figure(
                df_corpus,
                highlighted=set(last_result_ids) or None,
                query_point=last_query_coords,
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Entrena el mapa semántico con **app_visualize.py** y recarga.")

    with tab_pages:
        if last_images:
            n_cols = min(len(last_images), 3)
            img_cols = st.columns(n_cols)
            for i, (pn, img_bytes) in enumerate(sorted(last_images.items())):
                with img_cols[i % n_cols]:
                    st.image(img_bytes, caption=f"Página {pn}", width="stretch")
        elif last_page_nums and not pdf_path.exists():
            st.error(f"PDF no encontrado: `{pdf_path}`")
        else:
            st.info("Las páginas recuperadas aparecerán aquí tras una pregunta.")
