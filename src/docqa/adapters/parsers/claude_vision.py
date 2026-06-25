"""
DocumentParser backed by Claude Vision (Anthropic) — Phase 1 backbone for
scanned pages, reusing the same vision pattern as AnthropicExtractor.

Renders the page, asks Claude to return layout blocks in reading order as JSON
(type + normalised bbox + transcribed text / table markdown), and maps each
block to a ParsedElement with a PDF-point bbox. No GPU; cost per page, so it is
meant to run only on pages the triager flags as scanned (cascade strategy).
"""
from __future__ import annotations

import base64
import json
from typing import Any

import anthropic
from loguru import logger

from docqa.adapters.parsers._render import norm_bbox_to_points, render_page
from docqa.config import settings
from docqa.kernel.contracts import DocumentParser
from docqa.kernel.model import BBox, ElementType, ParsedElement

_PROMPT = """\
Eres un parser de documentos. Analiza la imagen de UNA página y devuelve su \
contenido en ORDEN DE LECTURA como JSON. Para cada bloque de layout:
- "type": uno de "title", "text", "table", "figure", "formula".
- "bbox": [x0, y0, x1, y1] NORMALIZADO entre 0 y 1 respecto al tamaño de la imagen \
(x derecha, y abajo).
- "text": transcripción FIEL del bloque. Para "table" usa Markdown de tabla. Para \
"figure" una breve descripción. No inventes cifras: transcribe exactamente lo que ves.
- "level": SOLO para "title" — profundidad del encabezado (1 = capítulo/sección \
principal, 2 = subsección, 3 = sub-subsección), según el tamaño y la jerarquía visual.

Devuelve SOLO el JSON, sin markdown ni explicación:
{"elements": [{"type": "...", "bbox": [..], "text": "...", "level": N}]}"""

_TYPE_MAP = {
    "title": ElementType.TITLE,
    "text": ElementType.TEXT,
    "table": ElementType.TABLE,
    "figure": ElementType.FIGURE,
    "formula": ElementType.FORMULA,
}


class ClaudeVisionParser(DocumentParser):
    def __init__(self, model: str | None = None, dpi: int = 200) -> None:
        self._model = model or settings.vlm_parser_model
        self._dpi = dpi
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def parse_page(
        self,
        file_path: str,
        page_num: int,
        *,
        is_scanned: bool = False,
    ) -> list[ParsedElement]:
        rp = render_page(file_path, page_num, dpi=self._dpi)
        b64 = base64.standard_b64encode(rp.png_bytes).decode()

        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=4096,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": "image/png", "data": b64},
                            },
                            {"type": "text", "text": _PROMPT},
                        ],
                    }
                ],
            )
            raw = response.content[0].text if response.content else ""
        except Exception as exc:  # noqa: BLE001
            logger.error("ClaudeVisionParser fallo en pág.{} de {}: {}", page_num, file_path, exc)
            return []

        return self._parse_response(raw, page_num, file_path, rp.width_pt, rp.height_pt)

    @staticmethod
    def _parse_response(
        raw: str, page_num: int, file_path: str, w_pt: float, h_pt: float
    ) -> list[ParsedElement]:
        from pathlib import Path

        doc_id = Path(file_path).stem
        try:
            data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
            blocks = data.get("elements", [])
        except Exception:
            logger.warning("ClaudeVisionParser: JSON no parseable en pág.{} — devuelve [].", page_num)
            return []

        elements: list[ParsedElement] = []
        for order, blk in enumerate(blocks):
            etype = _TYPE_MAP.get(str(blk.get("type", "text")).lower(), ElementType.TEXT)
            bbox_raw = blk.get("bbox") or [0.0, 0.0, 1.0, 1.0]
            try:
                bbox = norm_bbox_to_points(tuple(bbox_raw[:4]), w_pt, h_pt)
            except Exception:
                bbox = BBox(0.0, 0.0, w_pt, h_pt)
            level = blk.get("level")
            elements.append(
                ParsedElement(
                    doc_id=doc_id,
                    page_num=page_num,
                    element_type=etype,
                    bbox=bbox,
                    text=str(blk.get("text", "")).strip(),
                    reading_order=order,
                    heading_level=int(level) if etype == ElementType.TITLE and level else None,
                )
            )
        return elements
