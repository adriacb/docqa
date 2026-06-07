import gc
from pathlib import Path
from typing import Any

import torch
from loguru import logger

from docqa.config import settings
from docqa.kernel.contracts import PdfRenderer, Reranker
from docqa.kernel.model import SearchResult


class ArgusReranker(Reranker):
    """
    Reranker basado en Argus (Qwen3.5-VL-4B con MoE query-condicionado).

    Flujo:
        1. Para cada candidato recupera la imagen de la página via PdfRenderer.
        2. Embebe la query y las imágenes con Argus.
        3. Reordena por MaxSim y devuelve los k mejores.

    Argus requiere ~9.4 GB VRAM en bfloat16.
    ColQwen2 (embedder primario) ocupa ~3-4 GB → caben juntos en una RTX 4090.
    """

    def __init__(self, renderer: PdfRenderer, docs_path: Path | str) -> None:
        self._renderer = renderer
        self._docs_path = Path(docs_path)
        self._model: Any = None
        self._processor: Any = None
        self.load_model()

    # ------------------------------------------------------------------ #
    # Gestión de VRAM                                                      #
    # ------------------------------------------------------------------ #

    def load_model(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoProcessor

        logger.info("Cargando Argus '{}' en CUDA (bfloat16)…", settings.argus_model_name)
        self._processor = AutoProcessor.from_pretrained(
            settings.argus_model_name,
            trust_remote_code=True,
        )
        self._model = AutoModel.from_pretrained(
            settings.argus_model_name,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=True,
        ).eval()
        logger.info("Argus listo.")

    def unload_model(self) -> None:
        if self._model is None:
            return
        del self._model, self._processor
        self._model = None
        self._processor = None
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("Argus descargado, VRAM liberada.")

    # ------------------------------------------------------------------ #
    # Reranker contract                                                    #
    # ------------------------------------------------------------------ #

    def rerank(self, query: str, results: list[SearchResult], k: int) -> list[SearchResult]:
        if not results:
            return results

        logger.info("Argus reranking {} candidatos…", len(results))

        images, results = self._get_images(results)
        if not images:
            logger.warning("Ningún candidato tiene fichero en disco — devolviendo lista vacía.")
            return []

        query_vecs = self._embed_query(query)          # Tensor [num_q_tokens, dim]
        page_vecs_list = self._embed_pages(images)     # list[Tensor [num_patches, dim]]

        scored: list[tuple[float, SearchResult]] = []
        for result, page_vecs in zip(results, page_vecs_list):
            score = self._maxsim(query_vecs, page_vecs)
            scored.append((score, result))

        scored.sort(key=lambda x: x[0], reverse=True)

        out: list[SearchResult] = []
        for score, result in scored[:k]:
            result.score = score
            out.append(result)

        logger.info("Argus reranking completado. Top score: {:.4f}", out[0].score if out else 0.0)
        return out

    # ------------------------------------------------------------------ #
    # Internos                                                             #
    # ------------------------------------------------------------------ #

    def _get_images(self, results: list[SearchResult]) -> tuple[list[Any], list[SearchResult]]:
        from pdf2image import convert_from_bytes

        images: list[Any] = []
        valid: list[SearchResult] = []
        for r in results:
            pdf_path = self._docs_path / r.filename
            if not pdf_path.exists():
                logger.warning("Fichero no encontrado, se descarta del reranking: {}", pdf_path)
                continue
            # Bytes para que Poppler no gestione el path (workaround non-ASCII en Windows).
            data = pdf_path.read_bytes()
            imgs = convert_from_bytes(data, first_page=r.page_num, last_page=r.page_num)
            images.append(imgs[0])
            valid.append(r)
        return images, valid

    def _embed_pages(self, images: list[Any]) -> list[torch.Tensor]:
        all_vecs: list[torch.Tensor] = []
        bs = settings.argus_batch_size
        for offset in range(0, len(images), bs):
            batch = images[offset : offset + bs]
            inputs = self._processor.process_images(batch).to(self._model.device)
            with torch.no_grad():
                out = self._model(**inputs, use_cache=False)
            emb = self._extract_tensor(out)  # [batch, num_patches, dim]
            for e in emb:
                all_vecs.append(e.cpu().float())
        return all_vecs

    def _embed_query(self, query: str) -> torch.Tensor:
        inputs = self._processor.process_queries([query])
        _DROP = {"pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"}
        text_inputs = {k: v.to(self._model.device) for k, v in inputs.items() if k not in _DROP}

        # rope_deltas persiste de _embed_pages (imágenes). Si está activo, compute_3d_position_ids
        # aplica los deltas de imagen a la query de texto y produce position_ids incorrectos,
        # lo que colapsa cos a seq_len=0 en apply_rotary_pos_emb.
        self._model.rope_deltas = None

        with torch.no_grad():
            out = self._model(**text_inputs)
        emb = self._extract_tensor(out)  # [1, num_tokens, dim]
        return emb[0].cpu().float()

    @staticmethod
    def _extract_tensor(out: Any) -> torch.Tensor:
        """Extrae el tensor de embeddings sea cual sea el tipo de salida del modelo."""
        if isinstance(out, torch.Tensor):
            return out
        # ModelOutput / dataclass con atributo estándar
        for attr in ("embeddings", "last_hidden_state", "logits"):
            if hasattr(out, attr):
                val = getattr(out, attr)
                if isinstance(val, torch.Tensor):
                    return val
        # Dict-like (p.ej. BaseModelOutput iterado por keys)
        if hasattr(out, "items"):
            for val in out.values():
                if isinstance(val, torch.Tensor):
                    return val
        raise ValueError(
            f"No se pudo extraer un tensor de la salida del modelo. "
            f"Tipo: {type(out)}, keys/attrs: {list(out.keys()) if hasattr(out, 'keys') else dir(out)}"
        )

    @staticmethod
    def _maxsim(query_vecs: torch.Tensor, doc_vecs: torch.Tensor) -> float:
        # [num_q, dim] x [dim, num_d] → [num_q, num_d]
        sim = torch.matmul(query_vecs, doc_vecs.T)
        return sim.max(dim=1).values.sum().item()
