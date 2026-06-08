import gc
from typing import Any

import torch
from colpali_engine.models import ColQwen2, ColQwen2Processor
from loguru import logger

from docqa.config import settings
from docqa.kernel.contracts import EmbeddingModel
from docqa.kernel.model import EmbeddedPage, Page


class ColQwen2Embedder(EmbeddingModel):
    """
    Implementación de EmbeddingModel usando ColQwen2 directamente,
    sin el wrapper de Byaldi. Usa bfloat16 para maximizar throughput
    en Tensor Cores de GPUs Ampere/Ada.

    Soporta carga/descarga explícita de VRAM mediante load_model/unload_model
    para convivir con QwenLocalExtractor en el StructuredIngestPipeline.
    En el uso estándar (API/CLI) el modelo se carga en __init__ como antes.
    """

    def __init__(self) -> None:
        self._processor: ColQwen2Processor | None = None
        self._model: ColQwen2 | None = None
        self.load_model()

    # ------------------------------------------------------------------ #
    # Gestión explícita de VRAM (EmbeddingModel override)                 #
    # ------------------------------------------------------------------ #

    def load_model(self) -> None:
        """Carga el modelo en VRAM. No-op si ya está cargado."""
        if self._model is not None:
            return
        logger.info("Cargando '%s' en CUDA (bfloat16)…", settings.model_name)
        self._processor = ColQwen2Processor.from_pretrained(settings.model_name)
        self._model = ColQwen2.from_pretrained(
            settings.model_name,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        ).eval()
        logger.info("ColQwen2 listo.")

    def unload_model(self) -> None:
        """Descarga el modelo de VRAM y libera memoria. No-op si no está cargado."""
        if self._model is None:
            return
        del self._model, self._processor
        self._model = None
        self._processor = None
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("ColQwen2 descargado, VRAM liberada.")

    def embed_pages(self, pages: list[Page]) -> list[EmbeddedPage]:
        if self._model is None or self._processor is None:
            raise RuntimeError("Llama a load_model() antes de embed_pages().")

        results: list[EmbeddedPage] = []
        batch_size = settings.batch_size

        for offset in range(0, len(pages), batch_size):
            batch = pages[offset : offset + batch_size]
            images = [p.image for p in batch]

            inputs = self._processor.process_images(images).to(self._model.device)
            with torch.no_grad():
                embeddings = self._model(**inputs)  # [batch, num_patches, dim]

            for page, emb in zip(batch, embeddings):
                results.append(
                    EmbeddedPage(
                        doc_id=page.doc_id,
                        filename=page.filename,
                        page_num=page.page_num,
                        vectors=emb.cpu().float().numpy().tolist(),
                        metadata=page.metadata,
                    )
                )

        return results

    def embed_query(self, query: str) -> list[list[float]]:
        if self._model is None or self._processor is None:
            raise RuntimeError("Llama a load_model() antes de embed_query().")

        inputs = self._processor.process_queries([query])

        # Para queries de texto puro, dropeamos las claves de visión (pixel_values, etc.)
        # pero mantenemos mm_token_type_ids — en transformers >=5.x, Qwen2VL lo usa
        # para distinguir tokens de texto (0) e imagen (1). Sin él, la atención
        # calcula dims 0 → RuntimeError mat1/mat2.
        # ColQwen2Processor ya genera mm_token_type_ids=0 (todo texto) para queries.
        _DROP_KEYS = {"pixel_values", "image_grid_thw",
                      "pixel_values_videos", "video_grid_thw"}
        text_inputs = {k: v.to(self._model.device)
                       for k, v in inputs.items()
                       if k not in _DROP_KEYS}

        # rope_deltas persiste de embed_pages (imágenes). Si no se resetea,
        # compute_rope_position_ids aplica los deltas de imagen a la query de texto
        # y produce hidden_states con dim=0 → RuntimeError (27x0 @ 1536x1536).
        # Mismo patrón que el bug de Argus con Qwen3.5VL.
        self._model.rope_deltas = None

        with torch.no_grad():
            embedding = self._model(**text_inputs)  # [1, num_tokens, dim]
        return embedding[0].cpu().float().numpy().tolist()
