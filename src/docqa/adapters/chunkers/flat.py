"""
Phase 0 chunking strategy: one Chunk per page.

This is the baseline — it ignores the section tree entirely. The section_path
is synthesised as "p{N}" so the Chunk ID contract holds. Phase 1+ replaces this
with a SectionChunker that aligns chunks to HierarchyBuilder output.
"""
from __future__ import annotations

from docqa.kernel.contracts import Chunker, SectionNode
from docqa.kernel.model import Chunk, ElementType, ParsedElement


class FlatChunker(Chunker):
    """Groups all elements sharing a page into a single Chunk."""

    def chunk(
        self,
        elements: list[ParsedElement],
        *,
        filename: str,
        sections: list[SectionNode] | None = None,
    ) -> list[Chunk]:
        by_page: dict[int, list[ParsedElement]] = {}
        for el in elements:
            by_page.setdefault(el.page_num, []).append(el)

        chunks: list[Chunk] = []
        for page_num in sorted(by_page):
            page_elements = sorted(by_page[page_num], key=lambda e: e.reading_order)
            text = "\n".join(
                e.text for e in page_elements
                if e.element_type in (ElementType.TEXT, ElementType.TITLE) and e.text
            ).strip()
            if not text and not page_elements:
                continue
            doc_id = page_elements[0].doc_id
            types = sorted({e.element_type.value for e in page_elements})
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    filename=filename,
                    page_first=page_num,
                    page_last=page_num,
                    section_path=f"p{page_num}",
                    elements=page_elements,
                    text=text,
                    element_types=types,
                    metadata={"chunker": "flat"},
                )
            )
        return chunks
