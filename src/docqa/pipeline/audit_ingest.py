"""
Audit text-retrieval ingest pipeline (Phase 0).

Flow:  triage → parse (per page) → chunk → embed → store.

Coexists with IngestPipeline (visual MaxSim path) — it never touches the
`documents` table, only `chunks`. Orchestrates ports only; all model/DB detail
lives in adapters.
"""
from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Protocol

from loguru import logger


class Progress(Protocol):
    """Duck-typed per-step progress sink (e.g. api.progress.ProgressTracker)."""

    def start(self, name: str, detail: str | None = None) -> None: ...
    def done(self, name: str, detail: str | None = None) -> None: ...

from docqa.config import settings
from docqa.kernel.contracts import (
    ChartDescriber,
    Chunker,
    ChunkStore,
    DocumentParser,
    DocumentTriager,
    HierarchyBuilder,
    OutlineExtractor,
    TextEmbedder,
)
from docqa.kernel.model import FileIngestResult, IngestResult, ParsedElement
from docqa.pipeline.preprocess import strip_boilerplate


class AuditIngestPipeline:
    def __init__(
        self,
        triager: DocumentTriager,
        parser: DocumentParser,
        chunker: Chunker,
        embedder: TextEmbedder,
        store: ChunkStore,
        outline_extractor: OutlineExtractor | None = None,
        hierarchy: HierarchyBuilder | None = None,
        describer: ChartDescriber | None = None,
        parse_concurrency: int | None = None,
    ) -> None:
        self._triager = triager
        self._parser = parser
        self._chunker = chunker
        self._embedder = embedder
        self._store = store
        self._describer = describer  # Phase 2: describe figures when present (opt-in)
        # Optional structure extraction (Phase 3). When the outline anchors well,
        # elements get a real section_path; otherwise we leave it empty → flat chunks.
        self._outline = outline_extractor
        self._hierarchy = hierarchy
        # Parse pages concurrently — the VLM backbone is API/IO-bound (no GPU lock).
        self._parse_concurrency = (
            parse_concurrency
            if parse_concurrency is not None
            else settings.vlm_parser_concurrency
        )
        self._gpu_lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #

    def execute(self, file_path: str | Path, doc_id: str | None = None) -> int:
        """Ingesta un PDF en el índice de chunks. Devuelve nº de chunks indexados."""
        path = Path(file_path)
        effective_doc_id = doc_id or path.stem
        with self._gpu_lock:
            return self._ingest_one(str(path), path.name, effective_doc_id)

    async def execute_many(
        self,
        pdf_paths: list[tuple[str | Path, str | None]],
        progress: "Progress | None" = None,
    ) -> IngestResult:
        return await asyncio.to_thread(self._execute_many_sync, pdf_paths, progress)

    async def delete_document(self, doc_id: str) -> None:
        await asyncio.to_thread(self._store.delete_by_doc_id, doc_id)

    # ------------------------------------------------------------------ #
    # Internals                                                           #
    # ------------------------------------------------------------------ #

    def _execute_many_sync(
        self,
        pdf_paths: list[tuple[str | Path, str | None]],
        progress: "Progress | None" = None,
    ) -> IngestResult:
        result = IngestResult()
        t0 = time.monotonic()
        self._store.ensure_table()
        with self._gpu_lock:
            self._embedder.load_model()
            try:
                for raw_path, doc_id in pdf_paths:
                    path = Path(raw_path)
                    effective_doc_id = doc_id or path.stem
                    try:
                        n = self._ingest_one(
                            str(path), path.name, effective_doc_id, load_model=False,
                            progress=progress,
                        )
                        result.files.append(
                            FileIngestResult(
                                pdf_path=str(path),
                                doc_id=effective_doc_id,
                                pages_ingested=n,
                            )
                        )
                        result.total_pages += n
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("Fallo ingestando {}", path)
                        result.files.append(
                            FileIngestResult(
                                pdf_path=str(path),
                                doc_id=effective_doc_id,
                                pages_ingested=0,
                                error=str(exc),
                            )
                        )
            finally:
                self._embedder.unload_model()
        result.duration_s = time.monotonic() - t0
        return result

    def _ingest_one(
        self,
        file_path: str,
        filename: str,
        doc_id: str,
        *,
        load_model: bool = True,
        progress: "Progress | None" = None,
    ) -> int:
        def _start(name: str, detail: str | None = None) -> None:
            if progress is not None:
                progress.start(name, detail)

        def _done(name: str, detail: str | None = None) -> None:
            if progress is not None:
                progress.done(name, detail)

        self._store.ensure_table()

        _start("Triaje")
        triage = self._triager.triage(file_path)
        scanned = sum(1 for t in triage if t.is_scanned)
        _done("Triaje", f"{len(triage)} págs · {scanned} escaneadas")

        def _parse(page_num: int, is_scanned: bool) -> list[ParsedElement]:
            page_elements = self._parser.parse_page(file_path, page_num, is_scanned=is_scanned)
            for el in page_elements:
                el.doc_id = doc_id  # honour caller-supplied doc_id over path stem
            return page_elements

        # Parse pages concurrently (bounded), then concatenate in page order so
        # reading order across the document is preserved.
        _start("Parseo", f"{len(triage)} págs")
        workers = max(1, min(self._parse_concurrency, len(triage)))
        per_page: list[list[ParsedElement]] = [[] for _ in triage]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_parse, idx + 1, t.is_scanned): idx
                for idx, t in enumerate(triage)
            }
            for fut in as_completed(futures):
                per_page[futures[fut]] = fut.result()

        elements: list[ParsedElement] = [el for page in per_page for el in page]
        elements = strip_boilerplate(elements)
        _done("Parseo", f"{len(elements)} elementos")

        if self._describer is not None:
            _start("Figuras")
            self._describe_figures(elements, file_path)
            _done("Figuras")

        _start("Estructura")
        self._apply_structure(elements, filename)
        n_sec = len({e.section_path for e in elements if e.section_path})
        _done("Estructura", f"{n_sec} secciones" if n_sec else "flat")

        _start("Chunking")
        chunks = self._chunker.chunk(elements, filename=filename)
        chunks = [c for c in chunks if c.text]  # Phase 0: skip empty/figure-only chunks
        _done("Chunking", f"{len(chunks)} chunks")
        if not chunks:
            logger.warning("{}: 0 chunks con texto (¿escaneado? requiere Fase 1 OCR).", filename)
            return 0

        _start("Embeddings", f"{len(chunks)} chunks")
        if load_model:
            self._embedder.load_model()
        try:
            embeddings = self._embedder.embed_texts([c.text for c in chunks])
        finally:
            if load_model:
                self._embedder.unload_model()
        _done("Embeddings")

        _start("Indexado")
        self._store.upsert(chunks, embeddings)
        _done("Indexado", f"{len(chunks)} chunks")
        logger.info("{}: {} chunks indexados.", filename, len(chunks))
        return len(chunks)

    def _describe_figures(self, elements: list[ParsedElement], file_path: str) -> None:
        """Phase 2 (opt-in): turn FIGURE elements into retrievable text via a VLM."""
        if self._describer is None:
            return
        from docqa.adapters.parsers._render import render_crop
        from docqa.kernel.model import ElementType

        figures = [e for e in elements if e.element_type == ElementType.FIGURE and not e.text]
        if not figures:
            return

        def _describe(el: ParsedElement) -> None:
            try:
                crop = render_crop(file_path, el.page_num, el.bbox, dpi=settings.vlm_render_dpi)
                res = self._describer.describe(crop)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Descripción de figura falló (pág.{}): {}", el.page_num, exc)
                return
            parts = [res.get("description", "")]
            if res.get("extracted_data"):
                parts.append(f"Datos:\n{res['extracted_data']}")
            el.text = "\n".join(p for p in parts if p).strip()

        workers = max(1, min(self._parse_concurrency, len(figures)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_describe, figures))
        logger.info("Descritas {} figuras.", sum(1 for f in figures if f.text))

    def _apply_structure(self, elements: list[ParsedElement], filename: str) -> None:
        """
        Phase 3 quality gate: extract the outline, anchor it, and only persist
        section_path when anchoring is good enough. Otherwise leave it empty so
        the chunker falls back to flat (no fake structure).
        """
        if self._outline is None or self._hierarchy is None or not elements:
            return
        text = "\n".join(
            e.text for e in sorted(elements, key=lambda e: (e.page_num, e.reading_order)) if e.text
        )
        outline = self._outline.extract(text)
        if not outline:
            logger.info("{}: sin outline → chunks flat.", filename)
            return
        tagged = self._outline.tag_elements(elements, outline)
        ratio = tagged / len(outline)
        if ratio < settings.structure_min_anchor_ratio:
            logger.info(
                "{}: anclaje {:.0%} < {:.0%} → flat (sin estructura fiable).",
                filename, ratio, settings.structure_min_anchor_ratio,
            )
            for el in elements:
                el.section_path = ""  # discard partial/unreliable tags
            return
        self._hierarchy.build(elements)  # side effect: assigns section_path via lineage
        logger.info("{}: estructura aplicada (anclaje {:.0%}).", filename, ratio)
