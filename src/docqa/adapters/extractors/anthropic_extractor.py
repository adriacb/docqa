"""
Extractor de estructura de documento usando Claude Vision API (Anthropic).

Mismo contrato que QwenLocalExtractor / GeminiExtractor pero delega la
inferencia a claude-sonnet-4-6. Sin GPU local requerida.
load_model() / unload_model() son no-ops.
"""
from __future__ import annotations

import base64
import io
from typing import Any

import anthropic
from loguru import logger

from docqa.adapters.extractors.qwen import (
    _CONTEXT_BLOCK,
    _PROMPT,
    QwenLocalExtractor,
)
from docqa.config import settings
from docqa.kernel.contracts import StructureExtractor


class AnthropicExtractor(StructureExtractor):
    """
    StructureExtractor sobre Claude Vision (claude-sonnet-4-6 por defecto).

    Ventajas frente a QwenLocalExtractor:
      - Sin VRAM local.
      - Mayor capacidad de razonamiento sobre jerarquías complejas.

    Desventajas:
      - Coste por página.
      - Latencia de red.
    """

    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        self._model_name = model
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def load_model(self) -> None:
        logger.info("AnthropicExtractor ({}): API-based, sin carga local.", self._model_name)

    def unload_model(self) -> None:
        logger.info("AnthropicExtractor ({}): API-based, sin descarga.", self._model_name)

    def extract_sections(self, image: Any, current_tpath: list[str] | None = None) -> list[dict]:
        if current_tpath:
            prompt = _CONTEXT_BLOCK.format(tpath=" > ".join(current_tpath)) + _PROMPT
        else:
            prompt = _PROMPT

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.standard_b64encode(buf.getvalue()).decode()

        response = self._client.messages.create(
            model=self._model_name,
            max_tokens=1024,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )

        text = response.content[0].text if response.content else ""
        if not text:
            logger.warning("AnthropicExtractor: respuesta vacía — devuelve [].")
            return []

        logger.debug("AnthropicExtractor raw: {}", text)
        return QwenLocalExtractor._parse_sections(text)
