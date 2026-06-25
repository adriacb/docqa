from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Audit pipeline value objects
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BBox:
    """Bounding box in page-relative coordinates (points or pixels, consistent per doc)."""
    x0: float
    y0: float
    x1: float
    y1: float

    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)


class ElementType(str, Enum):
    TEXT = "text"
    TITLE = "title"
    TABLE = "table"
    FIGURE = "figure"
    FORMULA = "formula"


@dataclass
class ParsedElement:
    """
    Atomic unit produced by the document parser for a single layout block.
    Preserves full traceability: doc, page, bbox, reading order, element type.
    """
    doc_id: str
    page_num: int
    element_type: ElementType
    bbox: BBox
    text: str = ""
    # For TABLE elements: raw data as list-of-row-dicts (column names as keys)
    table_data: list[dict[str, Any]] | None = None
    # For FIGURE elements: path or identifier of the saved crop image
    figure_ref: str | None = None
    reading_order: int = 0
    # Heading depth for TITLE elements (1 = top level); None for non-headings.
    heading_level: int | None = None
    # Section this element belongs to, set by hierarchy propagation (e.g. "Cap.2 › 2.1").
    section_path: str = ""


@dataclass
class Chunk:
    """
    Indexable unit for text retrieval. Aggregates one or more ParsedElements
    that belong to the same logical section across one or more pages.

    The section_path is the canonical ID (e.g. "Sec.3 › 3.2 › Hallazgos").
    """
    doc_id: str
    filename: str
    # Inclusive page range [first, last] — spans multiple pages when sections cross page boundaries
    page_first: int
    page_last: int
    section_path: str          # human-readable hierarchical ID
    elements: list[ParsedElement] = field(default_factory=list)
    # Denormalised for fast retrieval without joining elements
    text: str = ""             # concatenated text of all TEXT/TITLE elements
    element_types: list[str] = field(default_factory=list)  # set of ElementType values present
    metadata: dict = field(default_factory=dict)

    @property
    def page_num(self) -> int:
        """Convenience: first page, keeps SearchResult-compatible interface."""
        return self.page_first


@dataclass
class ChunkSearchResult:
    """Result of a chunk-level text search (parallel to SearchResult for visual retrieval)."""
    chunk_id: str              # storage-assigned identifier
    doc_id: str
    filename: str
    page_first: int
    page_last: int
    section_path: str
    score: float
    text_snippet: str = ""   # UI-friendly truncation
    text: str = ""           # full chunk text — fed to the answer LLM
    element_types: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def page_num(self) -> int:
        return self.page_first


# ---------------------------------------------------------------------------
# Existing visual-retrieval domain objects (unchanged)
# ---------------------------------------------------------------------------

@dataclass
class Page:
    """Una página de un documento, lista para ser embebida."""
    doc_id: str
    filename: str
    page_num: int
    image: Any  # PIL.Image
    metadata: dict = field(default_factory=dict)


@dataclass
class EmbeddedPage:
    """Una página con sus vectores multi-patch listos para almacenar."""
    doc_id: str
    filename: str
    page_num: int
    vectors: list[list[float]]  # shape: [num_patches, embedding_dim]
    metadata: dict = field(default_factory=dict)


@dataclass
class SearchResult:
    """Resultado de una búsqueda semántica."""
    doc_id: str
    filename: str
    page_num: int
    score: float
    metadata: dict = field(default_factory=dict)


@dataclass
class FileIngestResult:
    """Resultado de ingesta para un único fichero PDF."""
    pdf_path: str
    doc_id: str
    pages_ingested: int
    error: str | None = None


@dataclass
class IngestResult:
    """Resultado agregado de una llamada a IngestPipeline.execute_many()."""
    files: list[FileIngestResult] = field(default_factory=list)
    total_pages: int = 0
    duration_s: float = 0.0

    @property
    def has_errors(self) -> bool:
        return any(f.error is not None for f in self.files)
