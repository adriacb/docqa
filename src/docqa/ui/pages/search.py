"""Página de búsqueda con ablaciones y traza completa."""
from __future__ import annotations

import streamlit as st

from docqa.ui.state import (
    build_search_pipeline,
    render_page_image,
    section_breadcrumb,
)

# ------------------------------------------------------------------ #
# Sidebar — configuración de ablaciones                               #
# ------------------------------------------------------------------ #

st.sidebar.header("Configuración")
top_k = st.sidebar.slider("Top-K resultados", 1, 10, 3)
use_reranker = st.sidebar.toggle("🤖 Argus Reranker", value=False)
use_router = st.sidebar.toggle("🧭 Self-Querying Router", value=False)
use_ctx_exp = st.sidebar.toggle("📖 Context Expansion", value=True)

oversample = top_k
if use_reranker:
    oversample = st.sidebar.slider(
        "Candidatos para reranker (oversample)",
        min_value=top_k,
        max_value=30,
        value=max(top_k, 5),
    )

st.sidebar.divider()
st.sidebar.caption(
    "**Pipeline activo:**  \n"
    + ("✅ Argus Reranker  \n" if use_reranker else "❌ Argus Reranker  \n")
    + ("✅ Self-Querying Router  \n" if use_router else "❌ Self-Querying Router  \n")
    + ("✅ Context Expansion" if use_ctx_exp else "❌ Context Expansion")
)

# ------------------------------------------------------------------ #
# Cabecera                                                             #
# ------------------------------------------------------------------ #

st.title("🔍 Búsqueda de documentos")

query = st.text_input(
    "Pregunta o consulta",
    placeholder="Escribe tu pregunta aquí…",
    label_visibility="collapsed",
)

buscar = st.button("Buscar", type="primary", use_container_width=False)

if not buscar or not query.strip():
    st.stop()

# ------------------------------------------------------------------ #
# Ejecución del pipeline                                               #
# ------------------------------------------------------------------ #

pipeline, _oversample = build_search_pipeline(
    use_router=use_router,
    use_reranker=use_reranker,
    use_context_exp=use_ctx_exp,
    oversample=oversample,
)

fetch_k = oversample if use_reranker else top_k

with st.spinner("Buscando…"):
    results = pipeline._execute_sync(query, k=fetch_k)

if not results:
    st.warning("Sin resultados para esa consulta.")
    st.stop()

# Si hay reranker, los resultados ya vienen reordenados y truncados a top_k.
# Si no, truncamos aquí para respetar top_k.
display_results = results[:top_k] if not use_reranker else results

# ------------------------------------------------------------------ #
# Resultados                                                           #
# ------------------------------------------------------------------ #

st.subheader(f"{len(display_results)} resultado(s) para: *{query}*")

for rank, result in enumerate(display_results, 1):
    with st.container(border=True):
        img_col, info_col = st.columns([1, 2], gap="large")

        with img_col:
            img = render_page_image(result)
            if img:
                st.image(img, width="stretch")
            else:
                st.caption("⚠️ Imagen no disponible")

        with info_col:
            # Título y posición
            score_label = "Score Argus" if use_reranker else "Score ColQwen2"
            st.markdown(f"### #{rank}")

            col_score, col_doc, col_pag = st.columns(3)
            col_score.metric(score_label, f"{result.score:.4f}")
            col_doc.metric("Documento", result.filename.replace(".pdf", ""), delta=None)
            col_pag.metric("Página", result.page_num)

            # Sección jerárquica
            breadcrumb = section_breadcrumb(result)
            if breadcrumb:
                parts = breadcrumb.split(" > ")
                st.markdown(
                    " › ".join(f"`{p}`" for p in parts),
                    help="Jerarquía de sección (HiSemRAG)",
                )
            else:
                st.caption("_Sin sección indexada_")

            # Metadata extra
            with st.expander("Metadata completa"):
                st.json({
                    "doc_id": result.doc_id,
                    "filename": result.filename,
                    "page_num": result.page_num,
                    "score": result.score,
                    "secciones": result.metadata.get("secciones", []),
                })
