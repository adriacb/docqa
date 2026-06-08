"""
Regresión: ColQwen2Embedder no debe corromper embed_query tras embed_pages.

Bug: Qwen2VL cachea rope_deltas en la instancia del modelo durante el
procesado de imágenes. Llamadas posteriores de texto puro usan esos deltas
obsoletos y producen hidden_states con dim=0, provocando:

    RuntimeError: mat1 and mat2 shapes cannot be multiplied (27x0 and 1536x1536)

Fix: self._model.rope_deltas = None antes de cada llamada a embed_query.
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

pytestmark = pytest.mark.gpu  # salta si no hay CUDA


@pytest.fixture(scope="module")
def embedder():
    from docqa.adapters.embedders.colqwen2 import ColQwen2Embedder
    return ColQwen2Embedder()


@pytest.fixture(scope="module")
def dummy_page():
    from docqa.kernel.model import Page
    img = Image.fromarray((np.ones((448, 448, 3)) * 255).astype("uint8"))
    return Page(doc_id="test", filename="test.pdf", page_num=1, image=img)


QUERIES = [
    "temario oposición",
    "temas preparar examen oposición",
    "requisitos convocatoria",
    "prueba de idiomas inglés TOEIC",
]


def test_embed_query_sequential(embedder):
    """Múltiples embed_query consecutivos deben funcionar sin rope_deltas stale."""
    for q in QUERIES:
        vecs = embedder.embed_query(q)
        assert len(vecs) > 0, f"embed_query devolvió lista vacía para '{q}'"
        assert len(vecs[0]) > 0, f"Vector vacío para '{q}'"


def test_embed_query_after_embed_pages(embedder, dummy_page):
    """embed_query debe funcionar después de embed_pages (el caso real del bug)."""
    embedded = embedder.embed_pages([dummy_page])
    assert len(embedded) == 1
    assert len(embedded[0].vectors) > 0

    for q in QUERIES[:2]:
        vecs = embedder.embed_query(q)
        assert len(vecs) > 0, f"embed_query falló tras embed_pages para '{q}'"
        assert len(vecs[0]) > 0
