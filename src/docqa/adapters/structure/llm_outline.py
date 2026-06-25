"""
Native-document outline extraction (Phase 3, branch B1).

One cheap text-only LLM pass per document: feed the extracted text to Haiku and
get the heading outline (title + level) in document order. No vision, no
per-page calls, no format-specific rules — generalises across languages/layouts.
The outline is then anchored back onto the parsed element stream by matching
heading titles, tagging those elements as TITLE with their level so the
hierarchy propagation can run.
"""
from __future__ import annotations

import json

import anthropic
from loguru import logger

from docqa.config import settings
from docqa.kernel.contracts import OutlineExtractor
from docqa.kernel.model import ElementType, ParsedElement

_MAX_CHARS = 60_000  # bound the prompt; headings are sparse so this covers long docs

_PROMPT = """\
Extrae el ESQUEMA de encabezados (índice) del siguiente documento. Devuelve SOLO
un JSON: una lista en orden de aparición de objetos {{"title": "...", "level": N}},
donde level 1 = sección de nivel superior (capítulo/parte/anejo), 2 = subsección, etc.
Copia el título EXACTAMENTE como aparece en el texto (misma puntuación y numeración).
No inventes encabezados ni incluyas texto de cuerpo. Si no hay estructura, devuelve [].

DOCUMENTO:
{text}

JSON:"""


def _norm(t: str) -> str:
    return " ".join((t or "").lower().split())


class LlmOutlineExtractor(OutlineExtractor):
    def __init__(self, model: str = "claude-haiku-4-5-20251001") -> None:
        self._model = model
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def extract(self, text: str) -> list[dict]:
        """Returns [{title, level}] in document order (empty if no structure)."""
        if not text.strip():
            return []
        try:
            resp = self._client.messages.create(
                model=self._model,
                max_tokens=2048,
                messages=[{"role": "user", "content": _PROMPT.format(text=text[:_MAX_CHARS])}],
            )
            raw = resp.content[0].text if resp.content else "[]"
            data = json.loads(raw[raw.find("["): raw.rfind("]") + 1])
        except Exception as exc:  # noqa: BLE001
            logger.warning("LlmOutlineExtractor falló: {} — sin outline.", exc)
            return []
        out = []
        for d in data:
            title = str(d.get("title", "")).strip()
            level = int(d.get("level", 1) or 1)
            if title:
                out.append({"title": title, "level": level})
        return out

    def tag_elements(self, elements: list[ParsedElement], outline: list[dict]) -> int:
        """
        Anchor outline titles onto the element stream (in order), marking matched
        elements as TITLE + heading_level. Returns the number of headings anchored.
        """
        ordered = sorted(elements, key=lambda e: (e.page_num, e.reading_order))
        norm_titles = [(_norm(o["title"]), o["level"]) for o in outline]
        ptr = 0  # forward pointer into elements, so we anchor in document order
        tagged = 0
        for ntitle, level in norm_titles:
            for i in range(ptr, len(ordered)):
                etext = _norm(ordered[i].text)
                if etext and (etext.startswith(ntitle) or ntitle.startswith(etext)):
                    ordered[i].element_type = ElementType.TITLE
                    ordered[i].heading_level = level
                    ptr = i + 1
                    tagged += 1
                    break
        return tagged
