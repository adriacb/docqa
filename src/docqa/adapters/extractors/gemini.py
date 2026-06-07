"""
Extractor de estructura de documento usando Gemini Vision API.

Implementa el mismo contrato StructureExtractor que QwenLocalExtractor
pero delega la inferencia a la API de Google — sin GPU local requerida.
load_model() / unload_model() son no-ops (retrocompatibles con el pipeline).
"""
from __future__ import annotations

import io
from typing import Any

from google import genai
from google.genai import types
from loguru import logger

from docqa.adapters.extractors.qwen import (
    _CONTEXT_BLOCK,
    _PROMPT,
    QwenLocalExtractor,
)
from docqa.config import settings
from docqa.kernel.contracts import StructureExtractor


class GeminiExtractor(StructureExtractor):
    """
    StructureExtractor sobre Gemini Vision (gemini-2.5-pro por defecto).

    Ventajas frente a QwenLocalExtractor:
      - Sin VRAM local: ideal para máquinas sin GPU o para ahorrar VRAM
        mientras ColQwen2 está cargado.
      - Modelo mucho más grande → mayor precisión en jerarquías complejas.

    Desventajas:
      - Coste por página (tokens de imagen + texto).
      - Latencia de red (~1-3 s/página vs ~2 s/página local).
    """

    def __init__(self, model: str = "gemini-2.5-pro") -> None:
        self._model_name = model
        self._client = genai.Client(api_key=settings.gemini_api_key)

    # ------------------------------------------------------------------ #
    # StructureExtractor — no-ops (sin VRAM local que gestionar)          #
    # ------------------------------------------------------------------ #

    def load_model(self) -> None:
        logger.info("GeminiExtractor ({}): API-based, sin carga local.", self._model_name)

    def unload_model(self) -> None:
        logger.info("GeminiExtractor ({}): API-based, sin descarga.", self._model_name)

    def extract_sections(self, image: Any, current_tpath: list[str] | None = None) -> list[dict]:
        """
        Envía la imagen a Gemini Vision y devuelve los nodos estructurales.

        Reutiliza los mismos _CONTEXT_BLOCK, _PROMPT y _parse_sections
        que QwenLocalExtractor para mantener comportamiento consistente.
        """
        if current_tpath:
            tpath_str = " > ".join(current_tpath)
            prompt = _CONTEXT_BLOCK.format(tpath=tpath_str) + _PROMPT
        else:
            prompt = _PROMPT

        # PIL Image → PNG bytes
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        image_bytes = buf.getvalue()

        response = self._client.models.generate_content(
            model=self._model_name,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                types.Part.from_text(text=prompt),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )

        text = response.text
        if not text:
            reason = (
                response.candidates[0].finish_reason
                if response.candidates
                else "unknown"
            )
            logger.warning(
                "GeminiExtractor: respuesta vacía (finish_reason={}) — devuelve [].",
                reason,
            )
            return []

        logger.debug("GeminiExtractor raw: {}", text)
        return QwenLocalExtractor._parse_sections(text)
