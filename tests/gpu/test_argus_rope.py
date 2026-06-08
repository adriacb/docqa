"""
Regresión: ArgusReranker no debe corromper _embed_query tras _embed_pages.

Bug: Qwen3.5VL cachea rope_deltas en la instancia durante el procesado de
imágenes. Llamadas posteriores de texto puro producen:

    RuntimeError: Sizes of tensors must match except in dimension 3.
                  Expected size 0 but got size 1

Fix: self._model.rope_deltas = None antes de cada llamada a _embed_query.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytestmark = pytest.mark.gpu  # salta si no hay CUDA


@pytest.fixture(scope="module")
def reranker():
    from docqa.adapters.rerankers.argus import ArgusReranker
    r = ArgusReranker.__new__(ArgusReranker)
    r._model = None
    r._processor = None
    r._renderer = None
    r._docs_path = Path(".")
    r.load_model()
    return r


@pytest.fixture
def dummy_image():
    return Image.fromarray((np.ones((448, 448, 3)) * 255).astype("uint8"))


QUERIES = [
    "temario oposición",
    "temas preparar examen oposición",
    "requisitos convocatoria",
    "prueba de idiomas inglés TOEIC",
]


def test_embed_query_sequential(reranker):
    """Múltiples _embed_query consecutivos deben funcionar sin rope_deltas stale."""
    for q in QUERIES:
        vec = reranker._embed_query(q)
        assert vec.shape[0] > 0, f"_embed_query devolvió shape vacía para '{q}'"
        assert vec.shape[1] > 0


def test_embed_query_after_embed_pages(reranker, dummy_image):
    """_embed_query debe funcionar después de _embed_pages (el caso real del bug)."""
    page_vecs = reranker._embed_pages([dummy_image])
    assert len(page_vecs) == 1
    assert page_vecs[0].shape[0] > 0

    for q in QUERIES[:2]:
        vec = reranker._embed_query(q)
        assert vec.shape[0] > 0, f"_embed_query falló tras _embed_pages para '{q}'"
        assert vec.shape[1] > 0
