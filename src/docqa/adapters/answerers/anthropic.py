"""
Answer synthesis client backed by Claude (Anthropic).

Implements the AnswerClient protocol of pipeline/audit_search.py. Separate from
AnthropicRouter (which emits routing JSON with a tiny token budget) — this one
produces long-form, citation-bearing answers. No GPU required.
"""
from __future__ import annotations

import anthropic
from loguru import logger

from docqa.config import settings


class AnthropicAnswerer:
    """Long-form answer generator (Sonnet by default for reasoning quality)."""

    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        self._model = model
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def generate(self, prompt: str, max_tokens: int = 1024) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.content[0].text if response.content else ""
        logger.debug("AnthropicAnswerer ({} tok): {}", max_tokens, text[:120])
        return text
