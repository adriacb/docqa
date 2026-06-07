"""Página de ingesta de PDFs."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import streamlit as st

from docqa.ui.state import get_embedder, get_store

st.title("📥 Ingesta de documentos")

# ------------------------------------------------------------------ #
# Configuración de ingesta                                             #
# ------------------------------------------------------------------ #

col1, col2 = st.columns(2)

with col1:
    pipeline_type = st.radio(
        "Tipo de pipeline",
        ["Simple (ColQwen2)", "Estructurada (secciones)"],
        help=(
            "**Simple**: solo ColQwen2. Rápido, sin metadata de secciones.  \n"
            "**Estructurada**: extrae jerarquía de secciones antes de vectorizar. "
            "Necesario para el Context Expansion y filtrado por sección."
        ),
    )

with col2:
    extractor_choice = "—"
    if pipeline_type == "Estructurada (secciones)":
        extractor_choice = st.radio(
            "Extractor de estructura",
            ["Claude (Anthropic)", "Qwen local (GPU)"],
            help=(
                "**Claude**: sin GPU local, más preciso, coste por página.  \n"
                "**Qwen local**: requiere ~7 GB VRAM, gratuito."
            ),
        )

delete_first = st.checkbox(
    "Borrar versión anterior del documento antes de ingestar",
    value=True,
    help="Recomendado para reingestiones. Evita duplicados en Qdrant.",
)

# ------------------------------------------------------------------ #
# Upload                                                               #
# ------------------------------------------------------------------ #

uploaded_files = st.file_uploader(
    "Arrastra uno o varios PDFs",
    type=["pdf"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("Sube al menos un PDF para continuar.")
    st.stop()

st.divider()

for uf in uploaded_files:
    doc_id = Path(uf.name).stem
    st.markdown(f"**{uf.name}** · doc_id: `{doc_id}`")

if not st.button("🚀 Iniciar ingesta", type="primary"):
    st.stop()

# ------------------------------------------------------------------ #
# Ejecución                                                            #
# ------------------------------------------------------------------ #

store = get_store()
progress = st.progress(0, text="Preparando…")
log_area = st.empty()
results_summary = []

for idx, uf in enumerate(uploaded_files):
    doc_id = Path(uf.name).stem
    content = uf.read()
    frac = idx / len(uploaded_files)

    progress.progress(frac, text=f"Procesando {uf.name}…")

    if delete_first:
        store.delete_by_doc_id(doc_id)
        log_area.info(f"🗑️ `{doc_id}` eliminado de Qdrant")

    # Guardar copia en DOCS_PATH para que el reranker pueda acceder a las páginas
    from docqa.config import settings
    docs_dir = Path(settings.docs_path)
    if docs_dir.exists():
        dest = docs_dir / uf.name
        dest.write_bytes(content)
        log_area.info(f"💾 Guardado en `{dest}`")

    t0 = time.monotonic()

    try:
        if pipeline_type == "Simple (ColQwen2)":
            from docqa.adapters.loaders.pdf import PdfLoader
            from docqa.pipeline.ingest import IngestPipeline

            loader = PdfLoader()
            embedder = get_embedder()
            pipeline = IngestPipeline(loader=loader, model=embedder, store=store)
            with st.spinner(f"Vectorizando {uf.name}… (puede tardar varios minutos)"):
                n = asyncio.run(pipeline.execute_upload([(content, uf.name, doc_id)])).total_pages

        else:
            from docqa.adapters.loaders.pdf import PdfLoader

            loader = PdfLoader()

            if extractor_choice == "Claude (Anthropic)":
                from docqa.adapters.extractors.anthropic_extractor import AnthropicExtractor
                extractor = AnthropicExtractor()
            else:
                from docqa.adapters.extractors.qwen import QwenLocalExtractor
                extractor = QwenLocalExtractor()

            from docqa.pipeline.ingest import StructuredIngestPipeline

            embedder = get_embedder()
            embedder.unload_model()

            # StructuredIngestPipeline necesita un fichero en disco.
            # Guardamos un temporal y lo borramos al terminar.
            import tempfile, os
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(content)
                tmp_path = tmp.name

            try:
                pipeline = StructuredIngestPipeline(
                    renderer=loader,
                    extractor=extractor,
                    model=embedder,
                    store=store,
                )
                n = pipeline.execute(tmp_path, doc_id)
            finally:
                os.unlink(tmp_path)

        elapsed = time.monotonic() - t0
        results_summary.append({"file": uf.name, "pages": n, "time": elapsed, "error": None})
        st.success(f"✅ `{uf.name}` — {n} páginas ingestadas en {elapsed:.1f}s")

    except Exception as exc:
        elapsed = time.monotonic() - t0
        results_summary.append({"file": uf.name, "pages": 0, "time": elapsed, "error": str(exc)})
        st.error(f"❌ `{uf.name}` — {exc}")

progress.progress(1.0, text="Completado")

# ------------------------------------------------------------------ #
# Resumen                                                              #
# ------------------------------------------------------------------ #

st.divider()
st.subheader("Resumen de ingesta")

import pandas as pd
df = pd.DataFrame(results_summary)
df.columns = ["Fichero", "Páginas", "Tiempo (s)", "Error"]
df["Tiempo (s)"] = df["Tiempo (s)"].round(1)
st.dataframe(df, use_container_width=True, hide_index=True)
