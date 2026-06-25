from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .model import (
    BBox,
    Chunk,
    ChunkSearchResult,
    ElementType,
    EmbeddedPage,
    Page,
    ParsedElement,
    SearchResult,
)


class DocumentLoader(ABC):
    """Contrato para cargar documentos y convertirlos en páginas."""

    @abstractmethod
    def load(self, path: Path) -> list[Page]: ...

    @abstractmethod
    def load_bytes(self, content: bytes, filename: str) -> list[Page]:
        """Carga un PDF desde bytes en memoria (sin fichero temporal)."""
        ...


class EmbeddingModel(ABC):
    """Contrato para extraer vectores de páginas y queries."""

    def load_model(self) -> None:
        """Carga el modelo en VRAM. No-op por defecto (retrocompatible)."""

    def unload_model(self) -> None:
        """Descarga el modelo de VRAM. No-op por defecto (retrocompatible)."""

    @abstractmethod
    def embed_pages(self, pages: list[Page]) -> list[EmbeddedPage]: ...

    @abstractmethod
    def embed_query(self, query: str) -> list[list[float]]:
        """Devuelve el multi-vector de la query: [num_tokens, dim]."""
        ...


class VectorStore(ABC):
    """Contrato para almacenar y buscar embeddings."""

    @abstractmethod
    def ensure_collection(self) -> None: ...

    @abstractmethod
    def upsert(self, pages: list[EmbeddedPage]) -> None: ...

    @abstractmethod
    def search(
        self,
        query_vectors: list[list[float]],
        k: int,
        section_filter: str | None = None,
    ) -> list[SearchResult]:
        """
        Búsqueda vectorial MaxSim.

        Args:
            query_vectors: Multi-vector de la query [num_tokens, dim].
            k: Número de resultados a devolver.
            section_filter: Si se especifica, restringe la búsqueda a páginas
                cuyo payload "secciones" contenga este valor (match exacto en
                alguno de los elementos de la lista).
        """
        ...

    @abstractmethod
    def get_unique_sections(self) -> list[str]:
        """
        Devuelve todas las rutas de sección únicas indexadas en la colección.
        Usado por el Self-Querying Router para presentar el "menú" al LLM.
        """
        ...

    @abstractmethod
    def get_pages_by_section(self, section_path: str) -> list[SearchResult]:
        """
        Recupera todas las páginas cuyo payload "secciones" contiene section_path.
        Sin búsqueda vectorial — scroll por metadato. Usado para Context Expansion.
        """
        ...

    @abstractmethod
    def delete_by_doc_id(self, doc_id: str) -> None:
        """Permite CRUD: borrar un documento completo por su ID."""
        ...


class PdfRenderer(ABC):
    """Renderiza páginas de un PDF a imágenes PIL y expone metadatos estructurales."""

    @abstractmethod
    def get_page_count(self, file_path: str) -> int:
        """Devuelve el número total de páginas del PDF sin renderizarlas."""
        ...

    @abstractmethod
    def render_batch(self, file_path: str, start_page: int, end_page: int) -> list[Any]:
        """Renderiza [start_page, end_page] (1-indexed, ambos inclusive). Devuelve PIL Images."""
        ...

    @abstractmethod
    def is_structurally_relevant(self, file_path: str, page_num: int) -> bool:
        """Heurística: ¿merece la pena analizar esta página con el VLM de estructura?"""
        ...


class Reranker(ABC):
    """Reordena resultados de búsqueda usando un modelo más potente."""

    def load_model(self) -> None:
        """Carga el modelo en VRAM. No-op por defecto."""

    def unload_model(self) -> None:
        """Descarga el modelo de VRAM. No-op por defecto."""

    @abstractmethod
    def rerank(self, query: str, results: list[SearchResult], k: int) -> list[SearchResult]:
        """
        Reordena `results` usando un modelo de mayor capacidad y devuelve los `k` mejores.

        Args:
            query: Query original (o semántica limpiada por el router).
            results: Candidatos recuperados por el retriever primario.
            k: Número de resultados finales a devolver.
        """
        ...


# ---------------------------------------------------------------------------
# Audit pipeline ports
# ---------------------------------------------------------------------------

@dataclass
class TriageResult:
    """Output of DocumentTriager: fast pre-scan that routes a page to the right parsers."""
    is_scanned: bool           # True → needs OCR
    has_figures: bool
    has_tables: bool
    text_density: float        # chars / px² — proxy for native-text richness


class DocumentTriager(ABC):
    """Quickly classifies each page so downstream parsers can be applied selectively."""

    @abstractmethod
    def triage(self, file_path: str) -> list[TriageResult]:
        """
        Returns one TriageResult per page (index = page_num - 1).
        Must be cheap — runs on every ingest before any VLM call.
        """
        ...


class DocumentParser(ABC):
    """
    Backbone parser: converts a single PDF page into structured ParsedElements.
    Implementations may use native text extraction (PyMuPDF) or a VLM (PaddleOCR-VL / MinerU).
    """

    @abstractmethod
    def parse_page(
        self,
        file_path: str,
        page_num: int,
        *,
        is_scanned: bool = False,
    ) -> list[ParsedElement]:
        """
        Parses one page and returns its elements in reading order.
        `is_scanned` hint allows the adapter to skip native text extraction.
        """
        ...


class ChartDescriber(ABC):
    """
    Uses a VLM to describe a figure crop and extract any data it contains.
    Applied only to pages classified as having figures (cascade strategy).
    """

    def load_model(self) -> None: ...
    def unload_model(self) -> None: ...

    @abstractmethod
    def describe(
        self,
        figure_crop: Any,   # PIL.Image of the figure region
        context: str = "",  # surrounding text for disambiguation
    ) -> dict[str, Any]:
        """
        Returns a dict with at least:
            description: str  — natural-language caption
            extracted_data: str | None  — table or values read from the chart
        """
        ...


class TextEmbedder(ABC):
    """
    Produces dense text embeddings for Chunk.text fields.
    Distinct from EmbeddingModel, which produces multi-vector visual patch embeddings.
    """

    def load_model(self) -> None: ...
    def unload_model(self) -> None: ...

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Returns one embedding vector per input string."""
        ...

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Returns the query embedding vector (single vector, not multi-vector)."""
        ...


class ChunkStore(ABC):
    """
    Stores and retrieves Chunks by text embedding + structured metadata filters.
    Parallel to VectorStore but for the text/chunk pipeline.
    """

    @abstractmethod
    def ensure_table(self) -> None: ...

    @abstractmethod
    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> list[str]:
        """Stores chunks with their embeddings; returns assigned chunk_ids."""
        ...

    @abstractmethod
    def search(
        self,
        query_vector: list[float],
        k: int,
        *,
        doc_id: str | None = None,
        section_path: str | None = None,
        element_types: list[ElementType] | None = None,
    ) -> list[ChunkSearchResult]:
        """
        Dense vector search with optional structured filters.
        All filters are AND-ed when present.
        """
        ...

    @abstractmethod
    def search_bm25(
        self,
        query: str,
        k: int,
        *,
        doc_id: str | None = None,
        section_path: str | None = None,
    ) -> list[ChunkSearchResult]: ...

    @abstractmethod
    def get_by_section(self, doc_id: str, section_path: str) -> list[ChunkSearchResult]:
        """Return the section and its descendants (prefix match), in document order."""
        ...

    @abstractmethod
    def get_unique_sections(self, doc_id: str) -> list[str]:
        """Distinct real section paths for a doc (excludes flat 'pN' fallbacks)."""
        ...

    @abstractmethod
    def list_documents(self) -> list[dict]:
        """Returns [{doc_id, filename, chunk_count, page_count}] for ingested docs."""
        ...

    @abstractmethod
    def delete_by_doc_id(self, doc_id: str) -> None: ...


@dataclass
class SectionNode:
    """Node in the document section tree produced by HierarchyBuilder."""
    level: int                         # 1 = chapter, 2 = section, 3 = subsection …
    title: str
    section_path: str                  # full path, e.g. "Cap.3 › 3.2"
    page_first: int
    page_last: int
    children: list["SectionNode"] = field(default_factory=list)
    element_ids: list[int] = field(default_factory=list)  # reading_order indices of elements


class ChunkReranker(ABC):
    """
    Cross-encoder reranker for the audit text path: rescoring query↔chunk pairs
    with a stronger model than the bi-encoder retriever. Parallel to Reranker
    (visual path) but operates on ChunkSearchResults.
    """

    def load_model(self) -> None: ...
    def unload_model(self) -> None: ...

    @abstractmethod
    def rerank(
        self, query: str, results: list[ChunkSearchResult], k: int
    ) -> list[ChunkSearchResult]:
        """Rescore `results` against `query` and return the top `k`."""
        ...


class Chunker(ABC):
    """
    Groups ParsedElements into indexable Chunks.

    Phase 0 uses a flat (page-level) strategy; later phases use a section-aware
    strategy driven by HierarchyBuilder output. Swapping the strategy must not
    touch the ingest use case — hence this port.
    """

    @abstractmethod
    def chunk(
        self,
        elements: list[ParsedElement],
        *,
        filename: str,
        sections: list[SectionNode] | None = None,
    ) -> list[Chunk]:
        """
        Builds chunks from a document's elements.
        `sections`, when provided, lets the chunker align chunks to the section tree.
        """
        ...


class OutlineExtractor(ABC):
    """
    Extracts a document's heading outline (title + level) and anchors it back
    onto the element stream — the generalizable structure signal for Phase 3.
    """

    @abstractmethod
    def extract(self, text: str) -> list[dict]:
        """Returns [{title, level}] in document order; [] when no structure."""
        ...

    @abstractmethod
    def tag_elements(self, elements: list[ParsedElement], outline: list[dict]) -> int:
        """Marks matched elements as TITLE+heading_level; returns count anchored."""
        ...


class HierarchyBuilder(ABC):
    """
    Reconstructs the document's section tree from a flat list of ParsedElements
    and stitches sections that cross page boundaries.
    """

    @abstractmethod
    def build(self, elements: list[ParsedElement]) -> list[SectionNode]:
        """
        Processes elements in reading order and returns the top-level section nodes.
        Each node carries its descendants and the page range it spans.
        """
        ...


# ---------------------------------------------------------------------------
# Existing ports (unchanged below)
# ---------------------------------------------------------------------------

class StructureExtractor(ABC):
    """Extrae el nombre de sección/capítulo de la imagen de una página."""

    @abstractmethod
    def load_model(self) -> None:
        """Carga el modelo en VRAM."""
        ...

    @abstractmethod
    def unload_model(self) -> None:
        """Descarga el modelo de VRAM y libera memoria."""
        ...

    @abstractmethod
    def extract_sections(self, image: Any, current_tpath: list[str] | None = None) -> list[dict]:
        """
        Devuelve todos los nodos estructurales detectados en la imagen,
        en orden de lectura de arriba a abajo.

        Cada nodo es un dict con:
            - "level": int  (1 = Parte/Capítulo, 2 = Sección, 3 = Sub-sección)
            - "title": str

        Args:
            image: PIL.Image de la página.
            current_tpath: Ruta jerárquica activa (ej: ["PART I", "CHAPTER 2"]).
                Se inyecta como contexto en el prompt del VLM para resolver
                títulos ambiguos. None = inicio del documento.

        Lista vacía si no hay secciones estructurales claras.
        """
        ...
