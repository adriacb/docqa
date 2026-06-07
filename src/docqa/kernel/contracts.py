from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .model import EmbeddedPage, Page, SearchResult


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
