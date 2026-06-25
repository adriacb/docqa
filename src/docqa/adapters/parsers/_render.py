"""
Shared helpers for VLM-based parsers: rasterize a PDF page and map model
bboxes (normalised 0..1 over the rendered image) back to PDF points, so every
ParsedElement keeps page-coordinate traceability regardless of render DPI.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import fitz

from docqa.kernel.model import BBox


@dataclass
class RenderedPage:
    image: Any           # PIL.Image (RGB)
    width_pt: float      # page width in PDF points
    height_pt: float     # page height in PDF points
    png_bytes: bytes     # PNG encoding of the render (for API uploads)


def render_page(file_path: str, page_num: int, dpi: int = 200) -> RenderedPage:
    """Rasterize one page (1-indexed) to a PIL image + PNG bytes at `dpi`."""
    from io import BytesIO

    from PIL import Image

    with fitz.open(file_path) as doc:
        page = doc[page_num - 1]
        rect = page.rect
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        png = pix.tobytes("png")
        img = Image.open(BytesIO(png)).convert("RGB")
    return RenderedPage(image=img, width_pt=rect.width, height_pt=rect.height, png_bytes=png)


def render_crop(file_path: str, page_num: int, bbox: BBox, dpi: int = 200) -> bytes:
    """Rasterize just the bbox region (PDF points) of a page → PNG bytes."""
    rect = fitz.Rect(bbox.x0, bbox.y0, bbox.x1, bbox.y1)
    with fitz.open(file_path) as doc:
        page = doc[page_num - 1]
        # Guard against degenerate/full-page boxes spilling outside the page.
        rect = rect & page.rect if not rect.is_empty else page.rect
        pix = page.get_pixmap(dpi=dpi, clip=rect, alpha=False)
        return pix.tobytes("png")


def norm_bbox_to_points(
    bbox: tuple[float, float, float, float],
    page_width_pt: float,
    page_height_pt: float,
) -> BBox:
    """Map a normalised [0..1] (x0,y0,x1,y1) bbox to PDF points (origin top-left)."""
    x0, y0, x1, y1 = bbox
    return BBox(
        x0=round(x0 * page_width_pt, 2),
        y0=round(y0 * page_height_pt, 2),
        x1=round(x1 * page_width_pt, 2),
        y1=round(y1 * page_height_pt, 2),
    )


def pixel_bbox_to_points(
    bbox: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    page_width_pt: float,
    page_height_pt: float,
) -> BBox:
    """Map a pixel-space (x0,y0,x1,y1) bbox over the render to PDF points."""
    x0, y0, x1, y1 = bbox
    sx = page_width_pt / img_w if img_w else 0.0
    sy = page_height_pt / img_h if img_h else 0.0
    return BBox(
        x0=round(x0 * sx, 2),
        y0=round(y0 * sy, 2),
        x1=round(x1 * sx, 2),
        y1=round(y1 * sy, 2),
    )
