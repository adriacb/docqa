"""
ChartDescriber backed by Claude Vision (Phase 2).

Describes a figure/chart crop and extracts any legible data, so figures become
retrievable text (description + values) instead of opaque images. Reuses the
Anthropic vision pattern; runs only on FIGURE elements (cascade) and is opt-in
via config to bound cost. No GPU.
"""
from __future__ import annotations

import base64
import json
from typing import Any

import anthropic
from loguru import logger

from docqa.config import settings
from docqa.kernel.contracts import ChartDescriber

_PROMPT = """\
Describe esta figura de un informe en español. Devuelve SOLO un JSON:
{{"description": "<qué muestra la figura, tipo de gráfico, ejes, tendencia>",
 "extracted_data": "<datos/cifras legibles como texto o tabla Markdown, o null>"}}
Transcribe las cifras EXACTAMENTE; no inventes valores. Si es un logo o adorno
sin datos, describe brevemente y pon extracted_data en null.{ctx}"""


class ClaudeChartDescriber(ChartDescriber):
    def __init__(self, model: str | None = None) -> None:
        self._model = model or settings.vlm_parser_model  # Haiku by default
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def describe(self, figure_crop: bytes, context: str = "") -> dict[str, Any]:
        """`figure_crop` is PNG bytes of the figure region."""
        b64 = base64.standard_b64encode(figure_crop).decode()
        ctx = f"\nContexto alrededor de la figura: {context[:500]}" if context else ""
        try:
            resp = self._client.messages.create(
                model=self._model,
                max_tokens=1024,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                            {"type": "text", "text": _PROMPT.format(ctx=ctx)},
                        ],
                    }
                ],
            )
            raw = (resp.content[0].text if resp.content else "").strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("ClaudeChartDescriber falló: {}", exc)
            return {"description": "", "extracted_data": None}
        try:
            data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
            return {
                "description": str(data.get("description", "")).strip(),
                "extracted_data": data.get("extracted_data") or None,
            }
        except Exception:
            # Model answered in prose instead of JSON — keep it as the description.
            return {"description": raw, "extracted_data": None}
