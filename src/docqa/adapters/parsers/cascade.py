"""
CascadeParser — applies the ADR-001 cascade principle: cheap native-text
extraction for born-digital pages, the expensive VLM backbone only for pages
the triager flagged as scanned.

Both delegates implement DocumentParser, so this is a pure composition with no
new model knowledge. Selecting the scanned-page backbone is a config concern
(see build_vlm_parser).
"""
from __future__ import annotations

from loguru import logger

from docqa.config import settings
from docqa.kernel.contracts import DocumentParser
from docqa.kernel.model import ParsedElement


class CascadeParser(DocumentParser):
    def __init__(self, native: DocumentParser, scanned: DocumentParser | None) -> None:
        self._native = native
        self._scanned = scanned

    def load_model(self) -> None:
        for p in (self._native, self._scanned):
            if p is not None and hasattr(p, "load_model"):
                p.load_model()

    def unload_model(self) -> None:
        for p in (self._native, self._scanned):
            if p is not None and hasattr(p, "unload_model"):
                p.unload_model()

    def parse_page(
        self,
        file_path: str,
        page_num: int,
        *,
        is_scanned: bool = False,
    ) -> list[ParsedElement]:
        if is_scanned and self._scanned is not None:
            return self._scanned.parse_page(file_path, page_num, is_scanned=True)
        return self._native.parse_page(file_path, page_num, is_scanned=is_scanned)


def build_vlm_parser() -> DocumentParser | None:
    """Construct the scanned-page backbone from settings.vlm_parser_backbone."""
    backbone = settings.vlm_parser_backbone.lower()
    if backbone in ("none", ""):
        return None
    if backbone == "claude":
        from docqa.adapters.parsers.claude_vision import ClaudeVisionParser

        return ClaudeVisionParser(dpi=settings.vlm_render_dpi)
    if backbone in ("paddleocr_vl", "paddle", "paddleocr"):
        from docqa.adapters.parsers.paddleocr_vl import PaddleOCRVLParser

        return PaddleOCRVLParser(dpi=settings.vlm_render_dpi)
    logger.warning("VLM_PARSER_BACKBONE desconocido: {!r} — sin parser de escaneados.", backbone)
    return None
