from pathlib import Path
from typing import Any

from pdf2image import convert_from_bytes, convert_from_path, pdfinfo_from_path

from docqa.kernel.contracts import DocumentLoader, PdfRenderer
from docqa.kernel.model import Page


class PdfLoader(DocumentLoader, PdfRenderer):
    """
    Convierte PDFs en listas de Pages (imágenes PIL).

    Implementa también PdfRenderer para el pipeline de ingesta estructurada:
    get_page_count / render_batch / is_structurally_relevant.
    """

    # ------------------------------------------------------------------ #
    # DocumentLoader                                                       #
    # ------------------------------------------------------------------ #

    def load(self, path: Path) -> list[Page]:
        path = Path(path)
        try:
            images = convert_from_path(str(path))
        except Exception as exc:
            raise RuntimeError(f"No se pudo abrir el PDF '{path}': {exc}") from exc

        return self._pages_from_images(images, doc_id=path.stem, filename=path.name)

    def load_bytes(self, content: bytes, filename: str) -> list[Page]:
        """Carga un PDF desde bytes en memoria — sin fichero temporal."""
        try:
            images = convert_from_bytes(content)
        except Exception as exc:
            raise RuntimeError(f"No se pudo abrir el PDF '{filename}': {exc}") from exc

        return self._pages_from_images(
            images,
            doc_id=Path(filename).stem,
            filename=filename,
        )

    # ------------------------------------------------------------------ #
    # PdfRenderer                                                          #
    # ------------------------------------------------------------------ #

    def get_page_count(self, file_path: str) -> int:
        """Usa pdfinfo de Poppler — rápido, no renderiza ninguna página."""
        info = pdfinfo_from_path(file_path)
        return int(info["Pages"])

    def render_batch(self, file_path: str, start_page: int, end_page: int) -> list[Any]:
        """Renderiza [start_page, end_page] (1-indexed, ambos inclusive)."""
        return convert_from_path(file_path, first_page=start_page, last_page=end_page)

    def is_structurally_relevant(self, file_path: str, page_num: int) -> bool:
        """
        Heurística: todas las páginas son candidatas por defecto.
        Sobrescribir para saltar portadas, índices, páginas en blanco, etc.
        """
        return True

    # ------------------------------------------------------------------ #
    # Helpers internos                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _pages_from_images(images: list[Any], *, doc_id: str, filename: str) -> list[Page]:
        return [
            Page(doc_id=doc_id, filename=filename, page_num=i + 1, image=img)
            for i, img in enumerate(images)
        ]
