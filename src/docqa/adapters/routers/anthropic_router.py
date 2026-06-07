"""
Self-Querying Router usando Claude (Anthropic) como LLM.

Implementa el protocolo LLMRouter de pipeline/search.py.
Sin GPU local requerida.
"""
from __future__ import annotations

import anthropic
from loguru import logger

from docqa.config import settings


class AnthropicRouter:
    """LLMRouter backed by Claude (claude-haiku-4-5 por velocidad y coste)."""

    def __init__(self, model: str = "claude-haiku-4-5-20251001") -> None:
        self._model = model
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def generate(self, prompt: str) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.content[0].text if response.content else ""
        logger.debug("AnthropicRouter raw: {}", text)
        return text
