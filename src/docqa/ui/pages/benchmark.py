"""Página de benchmark: compara configuraciones de retrieval side-by-side."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import streamlit as st

from docqa.ui.state import (
    build_search_pipeline,
    render_page_image,
    section_breadcrumb,
)

# ------------------------------------------------------------------ #
# Definición de configuraciones                                        #
# ------------------------------------------------------------------ #

@dataclass
class Config:
    name: str
    use_reranker: bool
    use_router: bool
    use_context_exp: bool
    oversample: int = 10


PRESETS: list[Config] = [
    Config("ColQwen2 baseline",              use_reranker=False, use_router=False, use_context_exp=False),
    Config("+ Context Expansion",            use_reranker=False, use_router=False, use_context_exp=True),
    Config("+ Router",                       use_reranker=False, use_router=True,  use_context_exp=True),
    Config("+ Argus Reranker",               use_reranker=True,  use_router=False, use_context_exp=True),
    Config("Router + Argus (full pipeline)", use_reranker=True,  use_router=True,  use_context_exp=True),
]

# ------------------------------------------------------------------ #
# Cabecera y controles                                                 #
# ------------------------------------------------------------------ #

st.title("📊 Benchmark de retrieval")
st.caption("Compara configuraciones sobre la misma query para visualizar el efecto de cada componente.")

query = st.text_input("Query de evaluación", placeholder="Escribe la consulta a comparar…")
top_k = st.slider("Top-K por configuración", 1, 5, 3)

st.markdown("**Configuraciones a comparar:**")
selected: list[Config] = []
cols_check = st.columns(len(PRESETS))
for i, preset in enumerate(PRESETS):
    with cols_check[i]:
        if st.checkbox(preset.name, value=(i < 2)):  # primeras 2 activas por defecto
            selected.append(preset)

if not st.button("▶ Ejecutar benchmark", type="primary") or not query.strip() or not selected:
    if not query.strip():
        st.info("Introduce una query para continuar.")
    elif not selected:
        st.warning("Selecciona al menos una configuración.")
    st.stop()

# ------------------------------------------------------------------ #
# Ejecución                                                            #
# ------------------------------------------------------------------ #

all_results: list[tuple[Config, list, float]] = []

progress = st.progress(0, text="Ejecutando configuraciones…")
for i, cfg in enumerate(selected):
    progress.progress(i / len(selected), text=f"Ejecutando: {cfg.name}…")
    pipeline, _ = build_search_pipeline(
        use_router=cfg.use_router,
        use_reranker=cfg.use_reranker,
        use_context_exp=cfg.use_context_exp,
        oversample=cfg.oversample,
    )
    fetch_k = cfg.oversample if cfg.use_reranker else top_k
    t0 = time.monotonic()
    results = pipeline._execute_sync(query, k=fetch_k)
    elapsed = time.monotonic() - t0
    display = results[:top_k] if not cfg.use_reranker else results
    all_results.append((cfg, display, elapsed))

progress.progress(1.0, text="Completado")

# ------------------------------------------------------------------ #
# Visualización side-by-side                                          #
# ------------------------------------------------------------------ #

st.divider()
st.subheader(f"Resultados para: *{query}*")

result_cols = st.columns(len(all_results))

for col, (cfg, results, elapsed) in zip(result_cols, all_results):
    with col:
        st.markdown(f"#### {cfg.name}")
        tags = []
        if cfg.use_reranker:    tags.append("🤖 Argus")
        if cfg.use_router:      tags.append("🧭 Router")
        if cfg.use_context_exp: tags.append("📖 CtxExp")
        if tags:
            st.caption(" · ".join(tags))
        st.caption(f"⏱ {elapsed:.2f}s")

        if not results:
            st.warning("Sin resultados")
            continue

        for rank, r in enumerate(results, 1):
            with st.container(border=True):
                img = render_page_image(r)
                if img:
                    st.image(img, use_container_width=True)

                st.markdown(f"**#{rank}** · score `{r.score:.4f}`")
                st.caption(f"pág. {r.page_num} · {r.filename}")

                breadcrumb = section_breadcrumb(r)
                if breadcrumb:
                    parts = breadcrumb.split(" > ")
                    st.markdown(" › ".join(f"`{p}`" for p in parts[-2:]))  # últimos 2 niveles

# ------------------------------------------------------------------ #
# Tabla resumen de scores                                              #
# ------------------------------------------------------------------ #

st.divider()
st.subheader("Comparativa de scores")

import pandas as pd

rows = []
for cfg, results, elapsed in all_results:
    for rank, r in enumerate(results, 1):
        rows.append({
            "Config": cfg.name,
            "Rank": rank,
            "Score": round(r.score, 4),
            "Fichero": r.filename,
            "Página": r.page_num,
            "Sección": section_breadcrumb(r).split(" > ")[-1] if section_breadcrumb(r) else "",
        })

if rows:
    df = pd.DataFrame(rows)
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Score": st.column_config.NumberColumn(format="%.4f"),
        },
    )
