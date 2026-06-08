"""
Test de regresion: verifica que ColQwen2Embedder puede embeber queries
multiples veces sin que rope_deltas de embed_pages corrompa las llamadas
posteriores a embed_query.

Mismo patron de bug que Argus (Qwen3.5VL) pero en Qwen2VL.

Requiere GPU + modelo descargado. Ejecutar con:
    uv run python scripts/test_colqwen2_rope.py
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    import torch
except ImportError:
    print("SKIP: torch no disponible")
    sys.exit(0)

if not torch.cuda.is_available():
    print("SKIP: CUDA no disponible")
    sys.exit(0)

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from docqa.adapters.embedders.colqwen2 import ColQwen2Embedder
from docqa.adapters.loaders.pdf import PdfLoader

print("Cargando ColQwen2...")
embedder = ColQwen2Embedder()
print("ColQwen2 listo.")

queries = [
    "temario oposicion",
    "temas preparar examen oposicion",
    "requisitos convocatoria",
    "prueba de idiomas ingles TOEIC",
]

# ------------------------------------------------------------------ #
# Test 1: multiples embed_query consecutivos                          #
# ------------------------------------------------------------------ #
print("\n--- Test 1: embed_query secuencial ---")
for i, q in enumerate(queries):
    try:
        vecs = embedder.embed_query(q)
        assert len(vecs) > 0 and len(vecs[0]) > 0, f"Shape inesperada: {len(vecs)}x{len(vecs[0])}"
        print(f"  [{i+1}] OK  shape=({len(vecs)}x{len(vecs[0])})  query='{q}'")
    except Exception as e:
        import traceback
        print(f"  [{i+1}] FAIL  query='{q}'")
        traceback.print_exc()
        sys.exit(1)

# ------------------------------------------------------------------ #
# Test 2: embed_pages seguido de embed_query (el caso real del bug)   #
# ------------------------------------------------------------------ #
print("\n--- Test 2: embed_pages -> embed_query ---")
try:
    from PIL import Image
    import numpy as np
    from docqa.kernel.model import Page

    dummy_img = Image.fromarray((np.ones((448, 448, 3)) * 255).astype("uint8"))
    dummy_page = Page(doc_id="test", filename="test.pdf", page_num=1, image=dummy_img)

    embedded = embedder.embed_pages([dummy_page])
    print(f"  embed_pages OK  n_patches={len(embedded[0].vectors)}")

    for i, q in enumerate(queries[:2]):
        vecs = embedder.embed_query(q)
        assert len(vecs) > 0 and len(vecs[0]) > 0
        print(f"  embed_query [{i+1}] OK  shape=({len(vecs)}x{len(vecs[0])})  query='{q}'")

except Exception as e:
    import traceback
    print(f"  FAIL: {e}")
    traceback.print_exc()
    sys.exit(1)

print("\nOK: Todos los tests pasaron.")
