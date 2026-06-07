"""Página de gestión de documentos indexados."""
from __future__ import annotations

import streamlit as st

from docqa.ui.state import get_store

st.title("📚 Documentos indexados")

store = get_store()

# ------------------------------------------------------------------ #
# Listado                                                              #
# ------------------------------------------------------------------ #

with st.spinner("Consultando Qdrant…"):
    sections = store.get_unique_sections()

# Extraemos doc_ids únicos a partir de los payloads haciendo un scroll ligero
@st.cache_data(ttl=30, show_spinner=False)
def list_documents() -> list[dict]:
    """Scroll por Qdrant para obtener doc_ids y filenames únicos."""
    client = store._client
    collection = store._collection

    seen: dict[str, dict] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            limit=500,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            doc_id = p.payload.get("doc_id", "")
            if doc_id not in seen:
                seen[doc_id] = {
                    "doc_id": doc_id,
                    "filename": p.payload.get("filename", ""),
                    "pages": 0,
                }
            seen[doc_id]["pages"] += 1
        if offset is None:
            break
    return sorted(seen.values(), key=lambda x: x["doc_id"])


docs = list_documents()

if not docs:
    st.info("No hay documentos indexados todavía.")
    st.stop()

st.caption(f"{len(docs)} documento(s) en la colección · {len(sections)} sección(es) indexadas")

# ------------------------------------------------------------------ #
# Tabla + acciones                                                     #
# ------------------------------------------------------------------ #

for doc in docs:
    with st.container(border=True):
        col_info, col_btn = st.columns([5, 1])
        with col_info:
            st.markdown(f"**{doc['doc_id']}**")
            st.caption(f"{doc['filename']} · {doc['pages']} páginas vectorizadas")
        with col_btn:
            if st.button("🗑️ Borrar", key=f"del_{doc['doc_id']}", type="secondary"):
                store.delete_by_doc_id(doc["doc_id"])
                st.success(f"'{doc['doc_id']}' eliminado.")
                st.cache_data.clear()
                st.rerun()

# ------------------------------------------------------------------ #
# Secciones indexadas                                                  #
# ------------------------------------------------------------------ #

if sections:
    with st.expander(f"Ver {len(sections)} secciones indexadas"):
        for s in sorted(sections):
            st.caption(s)
