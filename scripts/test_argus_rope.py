"""
Test de regresión: verifica que ArgusReranker puede embeber queries
múltiples veces sin que rope_deltas de _embed_pages corrompa la segunda llamada.

Requiere GPU + modelo descargado. Ejecutar con:
    uv run python scripts/test_argus_rope.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# ------------------------------------------------------------------ #
# Comprobaciones previas                                               #
# ------------------------------------------------------------------ #
try:
    import torch
except ImportError:
    print("SKIP: torch no disponible")
    sys.exit(0)

if not torch.cuda.is_available():
    print("SKIP: CUDA no disponible")
    sys.exit(0)

# ------------------------------------------------------------------ #
# Setup mínimo: solo el reranker, sin PdfLoader ni docs reales        #
# ------------------------------------------------------------------ #
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from docqa.adapters.rerankers.argus import ArgusReranker
from docqa.config import settings

print("Cargando Argus...")
reranker = ArgusReranker.__new__(ArgusReranker)
reranker._model = None
reranker._processor = None
reranker._renderer = None
reranker._docs_path = Path(".")
reranker.load_model()
print("Argus cargado.")

# ------------------------------------------------------------------ #
# Test 1: múltiples embed_query consecutivos                          #
# ------------------------------------------------------------------ #
queries = [
    "temario oposición",
    "temas preparar examen oposición",
    "requisitos convocatoria",
    "prueba de idiomas inglés TOEIC",
]

print("\n--- Test 1: embed_query secuencial ---")
for i, q in enumerate(queries):
    try:
        vec = reranker._embed_query(q)
        assert vec.shape[0] > 0 and vec.shape[1] > 0, f"Shape inesperada: {vec.shape}"
        print(f"  [{i+1}] OK  shape={tuple(vec.shape)}  query='{q}'")
    except Exception as e:
        print(f"  [{i+1}] FAIL  query='{q}'")
        print(f"       {e}")
        sys.exit(1)

# ------------------------------------------------------------------ #
# Test 2: embed_pages seguido de embed_query (el caso real del bug)   #
# ------------------------------------------------------------------ #
print("\n--- Test 2: embed_pages -> embed_query (simula rerank real) ---")
try:
    from PIL import Image
    import numpy as np

    # Imagen sintética blanca (simula una página PDF)
    dummy_img = Image.fromarray(
        (np.ones((448, 448, 3)) * 255).astype("uint8")
    )
    page_vecs = reranker._embed_pages([dummy_img])
    print(f"  embed_pages OK  n_patches={page_vecs[0].shape[0]}")

    # Ahora embed_query: sin el fix esto falla en la segunda+ llamada
    for i, q in enumerate(queries[:2]):
        vec = reranker._embed_query(q)
        assert vec.shape[0] > 0, f"Shape inesperada: {vec.shape}"
        print(f"  embed_query [{i+1}] OK  shape={tuple(vec.shape)}  query='{q}'")

except Exception as e:
    import traceback
    print(f"  FAIL: {e}")
    traceback.print_exc()
    sys.exit(1)

print("\nOK: Todos los tests pasaron.")
