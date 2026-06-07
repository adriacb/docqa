"""
Recursos compartidos entre páginas Streamlit.

Usa @st.cache_resource para que los modelos pesados (ColQwen2, Argus)
se carguen una sola vez y sobrevivan los reruns.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st
from pdf2image import convert_from_bytes

from docqa.config import settings
from docqa.kernel.model import SearchResult


# ------------------------------------------------------------------ #
# Recursos cacheados                                                   #
# ------------------------------------------------------------------ #

@st.cache_resource(show_spinner="Cargando ColQwen2…")
def get_embedder():
    from docqa.adapters.embedders.colqwen2 import ColQwen2Embedder
    return ColQwen2Embedder()


@st.cache_resource(show_spinner="Conectando a PostgreSQL…")
def get_store():
    from docqa.adapters.stores.pgvector import PgVectorStore
    store = PgVectorStore()
    store.ensure_collection()
    return store


@st.cache_resource(show_spinner="Cargando Argus Reranker…")
def get_reranker():
    from docqa.adapters.loaders.pdf import PdfLoader
    from docqa.adapters.rerankers.argus import ArgusReranker
    return ArgusReranker(
        renderer=PdfLoader(),
        docs_path=Path(settings.docs_path),
    )


@st.cache_resource
def get_anthropic_router():
    from docqa.adapters.routers.anthropic_router import AnthropicRouter
    return AnthropicRouter()


# ------------------------------------------------------------------ #
# Helpers de UI                                                        #
# ------------------------------------------------------------------ #

def render_page_image(result: SearchResult) -> Any | None:
    """Devuelve PIL Image de la página. None si el fichero no existe."""
    pdf_path = Path(settings.docs_path) / result.filename
    if not pdf_path.exists():
        return None
    try:
        data = pdf_path.read_bytes()
        imgs = convert_from_bytes(data, first_page=result.page_num, last_page=result.page_num)
        return imgs[0] if imgs else None
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _get_pipeline(use_router: bool, use_reranker: bool, use_context_exp: bool):
    """Pipeline cacheado por combinación de flags — evita recrear el Lock en cada rerun."""
    from docqa.pipeline.search import SearchPipeline

    embedder = get_embedder()
    store = get_store()
    llm_client = get_anthropic_router() if use_router else None
    reranker = get_reranker() if use_reranker else None

    return SearchPipeline(
        model=embedder,
        store=store,
        llm_client=llm_client,
        reranker=reranker,
        context_expansion=use_context_exp,
    )


def build_search_pipeline(use_router: bool, use_reranker: bool, use_context_exp: bool, oversample: int):
    pipeline = _get_pipeline(use_router, use_reranker, use_context_exp)
    return pipeline, oversample if use_reranker else None


def section_breadcrumb(result: SearchResult) -> str:
    secciones: list[str] = result.metadata.get("secciones", [])
    if not secciones:
        return ""
    return secciones[-1]
