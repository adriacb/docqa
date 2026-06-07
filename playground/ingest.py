"""
Script de ingesta de PDFs.

Modos:
    directo  — construye los adaptadores en proceso y llama al pipeline.
    api      — llama al endpoint REST (requiere la API levantada).

Uso:
    # Ingesta directa (simple, sin estructura)
    uv run python playground/ingest.py ruta/al/doc.pdf

    # Ingesta directa con extracción de secciones (más lenta)
    uv run python playground/ingest.py ruta/al/doc.pdf --structured

    # Borrar versión anterior e reingestar
    uv run python playground/ingest.py ruta/al/doc.pdf --delete-first

    # Vía API (la API debe estar en marcha)
    uv run python playground/ingest.py ruta/al/doc.pdf --via-api

    # Forzar un doc_id distinto al stem del fichero
    uv run python playground/ingest.py ruta/al/doc.pdf --doc-id mi_id
"""

import argparse
import sys
import time
from pathlib import Path

from loguru import logger


# --------------------------------------------------------------------------- #
# Modos                                                                        #
# --------------------------------------------------------------------------- #

def ingest_direct(pdf_path: Path, doc_id: str, structured: bool, delete_first: bool) -> None:
    from docqa.adapters.embedders.colqwen2 import ColQwen2Embedder
    from docqa.adapters.loaders.pdf import PdfLoader
    from docqa.adapters.stores.qdrant import QdrantVectorStore

    store = QdrantVectorStore()
    store.ensure_collection()

    if delete_first:
        logger.info("Borrando '{}' de Qdrant…", doc_id)
        store.delete_by_doc_id(doc_id)

    loader = PdfLoader()

    if structured:
        from docqa.adapters.extractors.qwen import QwenLocalExtractor
        from docqa.pipeline.ingest import StructuredIngestPipeline

        embedder = ColQwen2Embedder()
        embedder.unload_model()  # StructuredIngestPipeline gestiona la VRAM por fases

        pipeline = StructuredIngestPipeline(
            renderer=loader,
            extractor=QwenLocalExtractor(),
            model=embedder,
            store=store,
        )
        logger.info("=== Ingesta estructurada (2 fases): {} ===", pdf_path.name)
        t0 = time.monotonic()
        n = pipeline.execute(str(pdf_path), doc_id)
        elapsed = time.monotonic() - t0
    else:
        from docqa.pipeline.ingest import IngestPipeline

        embedder = ColQwen2Embedder()
        pipeline = IngestPipeline(loader=loader, model=embedder, store=store)
        logger.info("=== Ingesta simple: {} ===", pdf_path.name)
        t0 = time.monotonic()
        n = pipeline.execute(pdf_path, doc_id)
        elapsed = time.monotonic() - t0

    print(f"\n✓ {n} páginas ingestadas en {elapsed:.1f}s  (doc_id={doc_id!r})")


def ingest_via_api(pdf_path: Path, doc_id: str, delete_first: bool, api_url: str) -> None:
    import json
    import urllib.request

    base = api_url.rstrip("/")

    if delete_first:
        logger.info("DELETE {}/documents/{}", base, doc_id)
        req = urllib.request.Request(
            f"{base}/documents/{doc_id}",
            method="DELETE",
        )
        try:
            urllib.request.urlopen(req)
            logger.info("Documento borrado.")
        except Exception as exc:
            logger.warning("No se pudo borrar (puede que no existiera): {}", exc)

    # POST /documents/path
    payload = json.dumps({"pdf_paths": [str(pdf_path)], "doc_ids": [doc_id]}).encode()
    req = urllib.request.Request(
        f"{base}/documents/path",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    logger.info("POST {}/documents/path", base)
    with urllib.request.urlopen(req) as resp:
        body = json.loads(resp.read())
    job_id = body["job_id"]
    logger.info("Job creado: {}", job_id)

    # Polling hasta completar
    print("Esperando resultado", end="", flush=True)
    while True:
        time.sleep(3)
        with urllib.request.urlopen(f"{base}/documents/jobs/{job_id}") as resp:
            status = json.loads(resp.read())
        st = status["status"]
        print(".", end="", flush=True)
        if st == "done":
            print()
            r = status.get("result", {})
            print(f"\n✓ {r.get('total_pages', '?')} páginas en {r.get('duration_s', '?'):.1f}s")
            if r.get("has_errors"):
                for f in r.get("files", []):
                    if f.get("error"):
                        logger.error("  {} → {}", f["pdf_path"], f["error"])
            break
        if st == "failed":
            print()
            logger.error("Job fallido: {}", status.get("error"))
            sys.exit(1)


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Ingesta de PDFs en docqa")
    parser.add_argument("pdf", help="Ruta al PDF a ingestar")
    parser.add_argument("--doc-id", default=None, help="ID del documento (default: stem del fichero)")
    parser.add_argument("--delete-first", action="store_true", help="Borra el doc de Qdrant antes de ingestar")
    parser.add_argument("--structured", action="store_true", help="Usa StructuredIngestPipeline (extrae secciones, más lento)")
    parser.add_argument("--via-api", action="store_true", help="Llama al endpoint REST en lugar de ingestar en proceso")
    parser.add_argument("--api-url", default="http://localhost:8000", help="URL base de la API (default: http://localhost:8000)")
    args = parser.parse_args()

    pdf_path = Path(args.pdf).resolve()
    if not pdf_path.exists():
        logger.error("Fichero no encontrado: {}", pdf_path)
        sys.exit(1)

    doc_id = args.doc_id or pdf_path.stem
    logger.info("PDF:    {}", pdf_path)
    logger.info("doc_id: {}", doc_id)

    if args.via_api:
        ingest_via_api(pdf_path, doc_id, args.delete_first, args.api_url)
    else:
        ingest_direct(pdf_path, doc_id, args.structured, args.delete_first)


if __name__ == "__main__":
    main()
