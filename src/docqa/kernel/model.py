from dataclasses import dataclass, field
from typing import Any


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
