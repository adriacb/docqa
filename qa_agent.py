"""
Mini agente Q&A multimodal: RAG search → páginas PDF → Gemini Vision responde.

El retrieval está registrado como una **tool** de pydantic-ai. El agente
decide cuándo buscar en el corpus y con qué query.

Flujo:
    pregunta → Agente decide → tool:rag_search → páginas relevantes →
    Gemini 2.5 Pro (visión) → respuesta

Uso:
    uv run python qa_agent.py "¿Cuál es la definición de guerra psicológica?"
    uv run python qa_agent.py "resumen de la parte 1" --top-k 5
    uv run python qa_agent.py "..." --pdf /ruta/al/doc.pdf
"""
from __future__ import annotations

import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"

# Pre-load pyarrow before any native DLL (gRPC, protobuf via pydantic-ai[google]) can
# set a Windows transaction context on the thread.  If pyarrow loads first its
# _fill_cache scan on sys.path dirs completes cleanly; subsequent DLL inits that
# briefly activate a TxF context can no longer trigger the WinError 6714 crash.
import pyarrow  # noqa: F401

import argparse
import asyncio
import io
from pathlib import Path

DEFAULT_PDF = Path(r"C:\Users\Adri\Downloads\2026A09_Bases_personal_experto_Inteligencia_Artificial_y_Ciencia_de_datos (1).pdf")


async def main(question: str, pdf_path: Path, top_k: int) -> None:
    import pdf2image
    from pydantic_ai import Agent, BinaryContent
    from loguru import logger

    from docqa.adapters.embedders.colqwen2 import ColQwen2Embedder
    from docqa.adapters.routers.gemini import GeminiRouter
    from docqa.adapters.stores.pgvector import PgVectorStore
    from docqa.pipeline.search import SearchPipeline

    # ------------------------------------------------------------------ #
    # 1. Construir pipeline de búsqueda                                    #
    # ------------------------------------------------------------------ #
    embedder = ColQwen2Embedder()
    store = PgVectorStore()
    store.ensure_collection()
    pipeline = SearchPipeline(
        model=embedder,
        store=store,
        llm_client=GeminiRouter(),
    )

    # ------------------------------------------------------------------ #
    # 2. Agente con tool de RAG                                            #
    # ------------------------------------------------------------------ #
    agent = Agent(
        "google-gla:gemini-2.5-pro",
        system_prompt=(
            "Eres un asistente experto en análisis de documentos. "
            "Usa la herramienta rag_search para buscar en el corpus antes de responder. "
            "Responde en el mismo idioma que la pregunta. "
            "Cita la página cuando sea relevante."
        ),
    )

    @agent.tool_plain
    async def rag_search(query: str) -> str:
        """Busca información relevante en el corpus de documentos indexados."""
        logger.info("🔍 Tool rag_search invocada con: {!r}", query)
        results = await pipeline.execute(query, k=top_k)

        if not results:
            return "No se encontraron páginas relevantes."

        page_nums = sorted({r.page_num for r in results})
        logger.info("Páginas recuperadas: {}", page_nums)

        # Construir contexto visual
        all_pdf_pages = pdf2image.convert_from_path(pdf_path, dpi=150)
        parts: list[str] = []
        for pn in page_nums:
            if 1 <= pn <= len(all_pdf_pages):
                parts.append(f"[Página {pn}] — secciones: {r.metadata.get('secciones', [])}")

        return (
            f"Páginas encontradas: {page_nums}\n"
            + "\n".join(parts)
        )

    # ------------------------------------------------------------------ #
    # 3. Ejecutar agente                                                   #
    # ------------------------------------------------------------------ #
    result = await agent.run(question)
    embedder.unload_model()

    print("\n" + "=" * 60)
    print(result.output)
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Q&A multimodal sobre el corpus")
    parser.add_argument("question", nargs="?", default="¿De qué trata el documento?")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    asyncio.run(main(args.question, args.pdf, args.top_k))
