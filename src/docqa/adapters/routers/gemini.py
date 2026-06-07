from google import genai
from google.genai import types
from loguru import logger

from docqa.config import settings


class GeminiRouter:
    """
    LLM Router usando Gemini Flash.
    Implementa el Protocol LLMRouter de SearchPipeline.
    """

    def __init__(self, model: str = "gemini-2.0-flash") -> None:
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._model = model

    def generate(self, prompt: str) -> str:
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                # JSON puro sin markdown, sin explicaciones
                response_mime_type="application/json",
            ),
        )
        text = response.text
        if not text:
            # Loggear finish_reason para diagnosticar safety blocks
            reason = (
                response.candidates[0].finish_reason
                if response.candidates
                else "unknown"
            )
            raise ValueError(f"Gemini devolvió respuesta vacía (finish_reason={reason})")
        logger.debug("Gemini raw response: {}", text)
        return text
