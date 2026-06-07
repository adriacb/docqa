"""
Playground: prueba de StructuredIngestPipeline + SearchPipeline HiSemRAG.

Uso:
    uv run python playground/test_structured_ingest.py [pdf] [opciones]

Opciones:
    --doc-id          ID de documento (default: stem del fichero)
    --query           Query de búsqueda de prueba
    --top-k           Número de resultados a mostrar (default: 3)
    --default-section Sección inicial cuando no se detecta ninguna (default: Preámbulo)
    --skip-ingest     Salta la fase de ingesta (útil para re-probar búsquedas)

Ejemplos:
    # Ingestar y buscar
    uv run python playground/test_structured_ingest.py

    # Solo buscar (sin reingestar)
    uv run python playground/test_structured_ingest.py --skip-ingest --query "summary of deciding on the purpose en part 1"
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from loguru import logger


# --------------------------------------------------------------------------- #
# Mock LLM Router — simula un LLM sin gastar dinero ni VRAM                   #
# --------------------------------------------------------------------------- #

class MockLLMRouter:
    """
    Simulador determinista del Self-Querying Router para testing local.

    Lee el "menú" de secciones que le pasa el SearchPipeline y hace un matching
    por keywords sobre la query del usuario. Devuelve el JSON que esperaría un
    LLM real (Gemini-Flash, GPT-4o-mini, Llama local, etc.).
    """

    def generate(self, prompt: str) -> str:
        # Extraer la query del usuario del prompt formateado
        user_input = ""
        if 'USER INPUT: "' in prompt:
            user_input = prompt.split('USER INPUT: "')[1].split('"')[0]

        # Extraer el menú de secciones disponibles del prompt
        valid_sections: list[str] = []
        if "AVAILABLE SECTIONS:" in prompt:
            menu_block = prompt.split("AVAILABLE SECTIONS:")[1].split("USER INPUT:")[0]
            for line in menu_block.strip().splitlines():
                line = line.strip().lstrip("- ").strip()
                if line:
                    valid_sections.append(line)

        # Separar query semántica de la intención de filtro
        semantic_query = user_input
        exact_filter = None

        # Detectar "en <sección>" al final de la query
        if " en " in user_input.lower():
            parts = user_input.lower().rsplit(" en ", 1)
            semantic_query = parts[0].strip()
            section_hint = parts[1].strip()

            # Matching: busca la sección del menú que mejor encaja con el hint
            for section in valid_sections:
                if section_hint in section.lower() or any(
                    word in section.lower()
                    for word in section_hint.split()
                    if len(word) > 3
                ):
                    exact_filter = section
                    break

        logger.debug(
            "MockLLMRouter: semantic_query={!r}  section_filter={!r}",
            semantic_query, exact_filter,
        )
        return json.dumps({
            "semantic_query": semantic_query,
            "exact_section_filter": exact_filter,
        })


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Test StructuredIngestPipeline + SearchPipeline HiSemRAG")
    parser.add_argument(
        "pdf",
        nargs="?",
        default=r"C:\Users\Adri\Documents\docs_test\CIA-RDP81-01043R002400220001-6.pdf",
        help="Ruta al PDF a ingestar",
    )
    parser.add_argument("--doc-id", default=None, help="ID de documento (default: stem del fichero)")
    parser.add_argument("--query", default="summary of deciding on the purpose", help="Query de búsqueda de prueba")
    parser.add_argument("--top-k", type=int, default=3, help="Número de resultados a mostrar")
    parser.add_argument("--default-section", default="Preámbulo", help="Sección inicial (default: Preámbulo)")
    parser.add_argument("--max-pages", type=int, default=None, help="Limita la ingesta a las primeras N páginas")
    parser.add_argument("--delete-first", action="store_true", help="Borra el documento de Qdrant antes de ingestar (limpia datos de runs anteriores)")
    parser.add_argument("--debug-pages", type=int, nargs="+", default=[], metavar="N", help="Imprime el payload raw de las páginas indicadas (ej: --debug-pages 13 14 15)")
    parser.add_argument("--skip-ingest", action="store_true", help="Salta la ingesta y va directo a búsqueda")
    args = parser.parse_args()

    pdf_path = Path(args.pdf).resolve()
    if not args.skip_ingest and not pdf_path.exists():
        logger.error("No se encontró el fichero: {}", pdf_path)
        sys.exit(1)

    doc_id = args.doc_id or pdf_path.stem
    logger.info("PDF: {}", pdf_path)
    logger.info("doc_id: {}", doc_id)

    # ---------------------------------------------------------------------- #
    # Construcción de dependencias                                             #
    # ---------------------------------------------------------------------- #
    from docqa.adapters.embedders.colqwen2 import ColQwen2Embedder
    from docqa.adapters.extractors.qwen import QwenLocalExtractor
    from docqa.adapters.extractors.gemini import GeminiExtractor
    from docqa.adapters.loaders.pdf import PdfLoader
    from docqa.adapters.routers.gemini import GeminiRouter
    from docqa.adapters.stores.qdrant import QdrantVectorStore
    from docqa.pipeline.ingest import StructuredIngestPipeline
    from docqa.pipeline.search import SearchPipeline

    store = QdrantVectorStore()
    store.ensure_collection()

    # ColQwen2Embedder carga el modelo en __init__ — para el pipeline estructurado
    # lo descargamos de inmediato: StructuredIngestPipeline lo recargará en fase 2.
    embedder = ColQwen2Embedder()
    embedder.unload_model()

    # ---------------------------------------------------------------------- #
    # Fase de ingesta                                                          #
    # ---------------------------------------------------------------------- #
    pages_ingested = 0
    if not args.skip_ingest and args.delete_first:
        logger.info("Borrando documento '{}' de Qdrant antes de ingestar…", doc_id)
        store.delete_by_doc_id(doc_id)

    if not args.skip_ingest:
        ingest = StructuredIngestPipeline(
            renderer=PdfLoader(),
            extractor=GeminiExtractor(), #QwenLocalExtractor(),
            model=embedder,
            store=store,
            batch_size=4,
            default_section=args.default_section,
        )
        logger.info("=== Iniciando ingesta estructurada ===")
        pages_ingested = ingest.execute(str(pdf_path), doc_id, max_pages=args.max_pages)
        logger.info("=== Ingesta completada: {} páginas ===", pages_ingested)

    # ---------------------------------------------------------------------- #
    # Fase de búsqueda (Self-Querying HiSemRAG)                               #
    # ---------------------------------------------------------------------- #
    if args.query:
        logger.info("=== Búsqueda Self-Querying: {!r} (top-{}) ===", args.query, args.top_k)
        embedder.load_model()

        search = SearchPipeline(
            model=embedder,
            store=store,
            llm_client=GeminiRouter(),
        )
        results = asyncio.run(search.execute(args.query, k=args.top_k))

        # Agrupación visual por sección (Context Expansion)
        from collections import defaultdict
        grouped: dict[str, list] = defaultdict(list)
        for r in results:
            secciones = r.metadata.get("secciones", [])
            key = secciones[-1] if secciones else "Sin sección"
            grouped[key].append(r)

        print("\n--- Resultados agrupados por sección ---")
        for seccion, pages in grouped.items():
            pages_sorted = sorted(pages, key=lambda x: x.page_num)
            hits = [p for p in pages_sorted if p.score > 0]
            score_str = f"  (hit score={max(p.score for p in hits):.4f})" if hits else ""
            print(f"\n  {seccion}{score_str}")
            for p in pages_sorted:
                tag = "★" if p.score > 0 else "·"
                print(f"    {tag} pág.{p.page_num}")

        # Mostrar secciones disponibles (útil para depurar el filtro)
        print("\n--- Secciones indexadas en Qdrant ---")
        for s in store.get_unique_sections():
            print(f"  {s}")

        # Debug: payload raw de páginas clave para verificar multi-linaje
        if args.debug_pages:
            from qdrant_client import models as qmodels
            print(f"\n--- Payload raw de páginas {args.debug_pages} ---")
            for pn in args.debug_pages:
                hits, _ = store._client.scroll(
                    collection_name=store._collection,
                    scroll_filter=qmodels.Filter(must=[
                        qmodels.FieldCondition(key="doc_id", match=qmodels.MatchValue(value=doc_id)),
                        qmodels.FieldCondition(key="page_num", match=qmodels.MatchValue(value=pn)),
                    ]),
                    limit=1, with_payload=True, with_vectors=False,
                )
                if hits:
                    print(f"  pág.{pn} secciones = {hits[0].payload.get('secciones', [])}")
                else:
                    print(f"  pág.{pn} — no encontrada en Qdrant")
    else:
        logger.info("Sin query — solo ingesta. Pasa --query para buscar.")

    if pages_ingested:
        print(f"\nTotal páginas ingestadas: {pages_ingested}")


if __name__ == "__main__":
    main()
