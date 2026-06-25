"""
Section-aware chunking (Phase 3).

Keeps chunks fine-grained (so dense embeddings stay sharp under the embedder's
token limit) but stamps each with the real section_path set by hierarchy
propagation. Multiple chunks share a section → structural questions resolve by
metadata filter, semantic ones by vector search.

Falls back to page-level chunks automatically when no element carries a
section_path (i.e. the structure signal was weak and the pipeline skipped it).
"""
from __future__ import annotations

from docqa.kernel.contracts import Chunker, SectionNode
from docqa.kernel.model import Chunk, ElementType, ParsedElement

# FIGURE included so described charts (Phase 2) become retrievable; empty
# figures contribute nothing and are filtered by the text check.
_TEXT_TYPES = (ElementType.TEXT, ElementType.TITLE, ElementType.TABLE, ElementType.FIGURE)


class SectionChunker(Chunker):
    def __init__(self, max_chars: int = 1400, overlap_chars: int = 250) -> None:
        self._max = max_chars
        self._overlap = overlap_chars

    def chunk(
        self,
        elements: list[ParsedElement],
        *,
        filename: str,
        sections: list[SectionNode] | None = None,
    ) -> list[Chunk]:
        ordered = sorted(elements, key=lambda e: (e.page_num, e.reading_order))
        structured = any(e.section_path for e in ordered)

        chunks: list[Chunk] = []
        for key, group in self._group(ordered, structured):
            for sub in self._split(group):
                text = "\n".join(
                    e.text for e in sub if e.element_type in _TEXT_TYPES and e.text
                ).strip()
                if not text:
                    continue
                chunks.append(
                    Chunk(
                        doc_id=sub[0].doc_id,
                        filename=filename,
                        page_first=min(e.page_num for e in sub),
                        page_last=max(e.page_num for e in sub),
                        section_path=key,
                        elements=sub,
                        text=text,
                        element_types=sorted({e.element_type.value for e in sub}),
                        metadata={"chunker": "section" if structured else "flat"},
                    )
                )
        return chunks

    def _group(
        self, ordered: list[ParsedElement], structured: bool
    ) -> list[tuple[str, list[ParsedElement]]]:
        """Contiguous runs sharing a section_path (structured) or a page (flat)."""
        groups: list[tuple[str, list[ParsedElement]]] = []
        for e in ordered:
            key = e.section_path if (structured and e.section_path) else f"p{e.page_num}"
            if not groups or groups[-1][0] != key:
                groups.append((key, []))
            groups[-1][1].append(e)
        return groups

    def _split(self, els: list[ParsedElement]) -> list[list[ParsedElement]]:
        """
        Split a section's elements into windows of up to max_chars, carrying a
        small trailing overlap into the next window so facts at a chunk boundary
        aren't lost to either side.
        """
        out: list[list[ParsedElement]] = []
        cur: list[ParsedElement] = []
        n = 0
        for e in els:
            t = e.text or ""
            if cur and n + len(t) > self._max:
                out.append(cur)
                # Seed the next window with trailing elements up to overlap_chars.
                carry: list[ParsedElement] = []
                cn = 0
                for prev in reversed(cur):
                    pt = len(prev.text or "")
                    if cn + pt > self._overlap:
                        break
                    carry.insert(0, prev)
                    cn += pt
                cur, n = list(carry), cn
            cur.append(e)
            n += len(t)
        if cur:
            out.append(cur)
        return out
