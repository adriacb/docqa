"""
Entry point CLI: cablea las capas y ejecuta un ejemplo de ingesta + búsqueda.
"""
import asyncio
from pathlib import Path

from docqa.adapters.embedders.colqwen2 import ColQwen2Embedder
from docqa.adapters.loaders.pdf import PdfLoader
from docqa.adapters.stores.pgvector import PgVectorStore
from docqa.config import settings
from docqa.pipeline.ingest import IngestPipeline
from docqa.pipeline.search import SearchPipeline


def build_dependencies() -> tuple[IngestPipeline, SearchPipeline]:
    loader = PdfLoader()
    model = ColQwen2Embedder()
    store = PgVectorStore()

    store.ensure_collection()

    ingest = IngestPipeline(loader=loader, model=model, store=store)
    search = SearchPipeline(model=model, store=store)
    return ingest, search


async def _main() -> None:
    ingest, search = build_dependencies()

    # --- Ingesta: todos los PDFs de la carpeta (sync, CLI) ---
    docs_dir = Path(settings.docs_path)
    pdfs = sorted(docs_dir.glob("*.pdf"))
    if not pdfs:
        print(f"No se encontraron PDFs en {docs_dir}")
        return

    total = 0
    for pdf in pdfs:
        doc_id = pdf.stem.upper().replace(" ", "_")
        n = ingest.execute(pdf_path=pdf, doc_id=doc_id)
        print(f"  {pdf.name}: {n} páginas ingestadas (doc_id={doc_id})")
        total += n
    print(f"Total ingestado: {total} páginas de {len(pdfs)} documentos.\n")

    # --- Búsqueda ---
    query = "¿proyectos personales?"
    print(f"Query: {query!r}")
    results = await search.execute(query, k=3)
    for r in results:
        print(f"  [{r.score:.4f}] {r.filename} · pág. {r.page_num} (doc: {r.doc_id})")


def main() -> None:
    asyncio.run(_main())


if __name__ == "__main__":
    main()
