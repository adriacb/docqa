"""
DocumentParser backed by PaddleOCR-VL (local, self-hosted) — Phase 1 backbone
hardened for real scans (skew, stamps, multilingual), with precise bboxes.

Uses the high-level `paddleocr.PaddleOCRVL` pipeline. Heavy import (PaddlePaddle)
is deferred to load_model() so the rest of the app imports fine without it:

    pip install paddleocr        # pulls paddlepaddle / paddlepaddle-gpu

The output-field mapping in `_blocks_from_result` targets the PP-StructureV3 /
PaddleOCR-VL schema (parsing_res_list with block_label/content/bbox). Field
names have drifted across versions — validate against your installed build and
adjust the mapper if needed; it is intentionally isolated for that reason.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from docqa.adapters.parsers._render import pixel_bbox_to_points, render_page
from docqa.config import settings
from docqa.kernel.contracts import DocumentParser
from docqa.kernel.model import BBox, ElementType, ParsedElement

# PaddleOCR-VL / PP-Structure layout labels → domain element types.
_LABEL_MAP = {
    "title": ElementType.TITLE,
    "doc_title": ElementType.TITLE,
    "paragraph_title": ElementType.TITLE,
    "text": ElementType.TEXT,
    "abstract": ElementType.TEXT,
    "content": ElementType.TEXT,
    "reference": ElementType.TEXT,
    "table": ElementType.TABLE,
    "image": ElementType.FIGURE,
    "figure": ElementType.FIGURE,
    "chart": ElementType.FIGURE,
    "formula": ElementType.FORMULA,
    "equation": ElementType.FORMULA,
}


class PaddleOCRVLParser(DocumentParser):
    def __init__(self, dpi: int = 200, lang: str | None = None) -> None:
        self._dpi = dpi
        self._lang = lang
        self._pipeline: Any = None

    def load_model(self) -> None:
        if self._pipeline is not None:
            return
        try:
            from paddleocr import PaddleOCRVL  # heavy: PaddlePaddle
        except ImportError as exc:  # noqa: BLE001
            raise RuntimeError(
                "PaddleOCR-VL no está instalado. Ejecuta `pip install paddleocr` "
                "(arrastra paddlepaddle)."
            ) from exc
        logger.info("Cargando PaddleOCR-VL…")
        # Defaults pull the standard PaddleOCR-VL models; override the VL model only
        # when a non-default name is configured.
        kwargs = {}
        if settings.paddleocr_vl_model and settings.paddleocr_vl_model != "PaddleOCR-VL":
            kwargs["vl_rec_model_name"] = settings.paddleocr_vl_model
        self._pipeline = PaddleOCRVL(**kwargs)
        logger.info("PaddleOCR-VL listo.")

    def unload_model(self) -> None:
        if self._pipeline is None:
            return
        del self._pipeline
        self._pipeline = None
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
        logger.info("PaddleOCR-VL descargado.")

    def parse_page(
        self,
        file_path: str,
        page_num: int,
        *,
        is_scanned: bool = False,
    ) -> list[ParsedElement]:
        if self._pipeline is None:
            self.load_model()

        rp = render_page(file_path, page_num, dpi=self._dpi)
        img = np.array(rp.image)  # RGB HxWx3
        img_h, img_w = img.shape[:2]

        try:
            results = self._pipeline.predict(input=img)
        except Exception as exc:  # noqa: BLE001
            logger.error("PaddleOCR-VL fallo en pág.{} de {}: {}", page_num, file_path, exc)
            return []

        doc_id = Path(file_path).stem
        blocks = self._blocks_from_result(results)
        elements: list[ParsedElement] = []
        for order, (label, text, pix_bbox) in enumerate(blocks):
            etype = _LABEL_MAP.get(str(label).lower(), ElementType.TEXT)
            bbox = (
                pixel_bbox_to_points(pix_bbox, img_w, img_h, rp.width_pt, rp.height_pt)
                if pix_bbox
                else BBox(0.0, 0.0, rp.width_pt, rp.height_pt)
            )
            elements.append(
                ParsedElement(
                    doc_id=doc_id,
                    page_num=page_num,
                    element_type=etype,
                    bbox=bbox,
                    text=str(text or "").strip(),
                    reading_order=order,
                )
            )
        return elements

    @staticmethod
    def _blocks_from_result(results: Any) -> list[tuple[str, str, tuple | None]]:
        """
        Normalises PaddleOCR-VL output to (label, text, pixel_bbox) tuples.

        Isolated so a version-specific schema change only touches this method.
        Handles the common PP-StructureV3 shape: each result exposes `.json`
        with a `parsing_res_list` of blocks carrying block_label / block_content
        / block_bbox.
        """
        out: list[tuple[str, str, tuple | None]] = []
        for res in results:
            data = getattr(res, "json", None)
            if callable(data):
                data = data()
            if not isinstance(data, dict):
                data = getattr(res, "__dict__", {}) or {}
            parsing = (
                data.get("parsing_res_list")
                or data.get("res", {}).get("parsing_res_list")
                or []
            )
            for blk in parsing:
                label = blk.get("block_label") or blk.get("label") or "text"
                text = blk.get("block_content") or blk.get("content") or blk.get("text") or ""
                bbox = blk.get("block_bbox") or blk.get("bbox")
                pix = tuple(bbox[:4]) if bbox and len(bbox) >= 4 else None
                out.append((label, text, pix))
        return out
