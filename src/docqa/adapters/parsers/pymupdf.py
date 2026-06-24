"""
Phase 0 backbone parser + triager using PyMuPDF (fitz).

Native text extraction only: fast, CPU, no VLM. Produces ParsedElements with
real page-coordinate bboxes so the traceability invariant holds from day one.
Scanned pages (no extractable text) are detected by the triager and yield no
TEXT elements here — they become FIGURE placeholders until the Phase 1 VLM
backbone lands.
"""
from __future__ import annotations

import fitz  # PyMuPDF
from loguru import logger

from docqa.kernel.contracts import DocumentParser, DocumentTriager, TriageResult
from docqa.kernel.model import BBox, ElementType, ParsedElement


# Heuristic threshold: pages with less native text than this (chars) are
# treated as scanned/image pages that need OCR (Phase 1).
_SCANNED_TEXT_CHARS = 32


class PyMuPDFTriager(DocumentTriager):
    """Cheap per-page pre-scan: native-text density, presence of images/tables."""

    def triage(self, file_path: str) -> list[TriageResult]:
        results: list[TriageResult] = []
        with fitz.open(file_path) as doc:
            for page in doc:
                text = page.get_text("text") or ""
                area = max(1.0, page.rect.width * page.rect.height)
                has_figures = len(page.get_images(full=True)) > 0
                # find_tables is best-effort; guard against backend variance
                try:
                    has_tables = len(page.find_tables().tables) > 0
                except Exception:
                    has_tables = False
                results.append(
                    TriageResult(
                        is_scanned=len(text.strip()) < _SCANNED_TEXT_CHARS,
                        has_figures=has_figures,
                        has_tables=has_tables,
                        text_density=len(text) / area,
                    )
                )
        return results


class PyMuPDFParser(DocumentParser):
    """
    Native-text backbone parser. Emits one TEXT ParsedElement per layout block
    (reading order = block order from PyMuPDF), plus FIGURE placeholders for
    embedded images. Tables are not yet structured here (Phase 1).
    """

    def parse_page(
        self,
        file_path: str,
        page_num: int,
        *,
        is_scanned: bool = False,
    ) -> list[ParsedElement]:
        elements: list[ParsedElement] = []
        with fitz.open(file_path) as doc:
            page = doc[page_num - 1]  # fitz is 0-indexed; our domain is 1-indexed
            doc_id = _doc_id_from_path(file_path)

            order = 0
            if not is_scanned:
                blocks = page.get_text("blocks") or []
                # blocks: (x0, y0, x1, y1, text, block_no, block_type)
                for x0, y0, x1, y1, text, _bno, btype in sorted(blocks, key=lambda b: (b[1], b[0])):
                    if btype != 0:  # 0 = text block; 1 = image block
                        continue
                    text = (text or "").strip()
                    if not text:
                        continue
                    elements.append(
                        ParsedElement(
                            doc_id=doc_id,
                            page_num=page_num,
                            element_type=ElementType.TEXT,
                            bbox=BBox(x0, y0, x1, y1),
                            text=text,
                            reading_order=order,
                        )
                    )
                    order += 1

            # Figures (placeholder elements — described in Phase 2)
            for img in page.get_images(full=True):
                try:
                    rects = page.get_image_rects(img[0])
                except Exception:
                    rects = []
                rect = rects[0] if rects else page.rect
                elements.append(
                    ParsedElement(
                        doc_id=doc_id,
                        page_num=page_num,
                        element_type=ElementType.FIGURE,
                        bbox=BBox(rect.x0, rect.y0, rect.x1, rect.y1),
                        figure_ref=f"{doc_id}:p{page_num}:img{img[0]}",
                        reading_order=order,
                    )
                )
                order += 1

        if is_scanned and not elements:
            logger.debug("Page {} of {} is scanned with no native text — needs Phase 1 OCR.", page_num, file_path)
        return elements


def _doc_id_from_path(file_path: str) -> str:
    from pathlib import Path

    return Path(file_path).stem
