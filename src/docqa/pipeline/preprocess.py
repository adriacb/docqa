"""
Cross-page preprocessing of parsed elements before chunking.

Scanned/printed reports repeat the same header/footer on every page (stamps,
classification banners, declassification lines). Identical across pages, that
boilerplate dominates every chunk's embedding and compresses the semantic
space — hurting dense retrieval. We drop elements whose normalised text recurs
on a large fraction of the document's pages.
"""
from __future__ import annotations

from collections import defaultdict

from loguru import logger

from docqa.kernel.model import ParsedElement


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split())


def strip_boilerplate(
    elements: list[ParsedElement],
    *,
    min_pages: int = 3,
    frac: float = 0.6,
    min_len: int = 8,
) -> list[ParsedElement]:
    """
    Remove elements whose text repeats on >= max(min_pages, frac*pages) pages.

    No-op for short documents (< min_pages). Page numbers vary per page so they
    are not caught; only genuinely repeated boilerplate is removed.
    """
    page_nums = {e.page_num for e in elements}
    n_pages = len(page_nums)
    if n_pages < min_pages:
        return elements

    pages_with: dict[str, set[int]] = defaultdict(set)
    for e in elements:
        key = _norm(e.text)
        if len(key) >= min_len:
            pages_with[key].add(e.page_num)

    threshold = max(min_pages, int(frac * n_pages))
    boiler = {k for k, pgs in pages_with.items() if len(pgs) >= threshold}
    if not boiler:
        return elements

    kept = [e for e in elements if _norm(e.text) not in boiler]
    logger.info(
        "Boilerplate: {} líneas repetidas eliminadas ({} → {} elementos).",
        len(boiler), len(elements), len(kept),
    )
    return kept
