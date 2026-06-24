"""
TextEmbedder implementation using Qwen3-Embedding (dense, single-vector).

Distinct from ColQwen2Embedder, which produces multi-vector visual patch
embeddings. This one embeds Chunk.text for the audit text-retrieval path.

Uses last-token pooling + L2 normalisation, per the Qwen3-Embedding model card.
Queries are wrapped with the recommended instruction prefix; documents are not.
Lazy-loaded: the model is only pulled into VRAM on first use or load_model().
"""
from __future__ import annotations

import gc

import torch
import torch.nn.functional as F
from loguru import logger
from transformers import AutoModel, AutoTokenizer

from docqa.config import settings
from docqa.kernel.contracts import TextEmbedder

_QUERY_INSTRUCTION = (
    "Instruct: Given an audit question, retrieve the report passages that answer it\nQuery: "
)
_MAX_TOKENS = 512


def _last_token_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    # Right-padded → take the last non-pad token of each sequence.
    left_padded = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padded:
        return last_hidden[:, -1]
    lengths = attention_mask.sum(dim=1) - 1
    return last_hidden[torch.arange(last_hidden.shape[0], device=last_hidden.device), lengths]


class Qwen3TextEmbedder(TextEmbedder):
    def __init__(self, batch_size: int = 16) -> None:
        self._tokenizer = None
        self._model = None
        self._batch_size = batch_size

    def load_model(self) -> None:
        if self._model is not None:
            return
        name = settings.text_embedding_model
        logger.info("Cargando text embedder '{}' en CUDA…", name)
        self._tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
        self._model = AutoModel.from_pretrained(
            name, torch_dtype=torch.bfloat16, device_map="cuda"
        ).eval()
        logger.info("Text embedder listo (dim={}).", settings.text_embedding_dim)

    def unload_model(self) -> None:
        if self._model is None:
            return
        del self._model, self._tokenizer
        self._model = None
        self._tokenizer = None
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("Text embedder descargado, VRAM liberada.")

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            self.load_model()
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            inputs = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=_MAX_TOKENS,
                return_tensors="pt",
            ).to(self._model.device)
            with torch.no_grad():
                hidden = self._model(**inputs).last_hidden_state
            emb = _last_token_pool(hidden, inputs["attention_mask"])
            emb = F.normalize(emb, p=2, dim=1)
            out.extend(emb.cpu().float().numpy().tolist())
        return out

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._encode(texts)

    def embed_query(self, query: str) -> list[float]:
        return self._encode([_QUERY_INSTRUCTION + query])[0]
