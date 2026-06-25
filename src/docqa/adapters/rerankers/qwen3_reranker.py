"""
ChunkReranker using Qwen3-Reranker (cross-encoder) for the audit text path.

Qwen3-Reranker is a causal LM judged via the probability of the "yes" token
answering "does this document satisfy the query?". We score each query↔chunk
pair and reorder. Lazy-loaded; defaults to the 0.6B variant to stay light
alongside the embedder (configurable to -4B for quality).

Reference: Qwen3-Reranker model card (yes/no token-logit scoring).
"""
from __future__ import annotations

import gc

import torch
from loguru import logger
from transformers import AutoModelForCausalLM, AutoTokenizer

from docqa.config import settings
from docqa.kernel.contracts import ChunkReranker
from docqa.kernel.model import ChunkSearchResult

_INSTRUCTION = "Given an audit question, judge whether the document passage answers it."
_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on "
    'the Query and the Instruct provided. Note that the answer can only be "yes" or '
    '"no".<|im_end|>\n<|im_start|>user\n'
)
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
_MAX_LEN = 4096


class Qwen3ChunkReranker(ChunkReranker):
    def __init__(self, batch_size: int = 8) -> None:
        self._tok = None
        self._model = None
        self._true_id = None
        self._false_id = None
        self._prefix_ids: list[int] = []
        self._suffix_ids: list[int] = []
        self._batch_size = batch_size

    def load_model(self) -> None:
        if self._model is not None:
            return
        name = settings.chunk_reranker_model
        logger.info("Cargando reranker '{}' en CUDA…", name)
        self._tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self._model = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype=torch.bfloat16, device_map="cuda"
        ).eval()
        self._true_id = self._tok.convert_tokens_to_ids("yes")
        self._false_id = self._tok.convert_tokens_to_ids("no")
        self._prefix_ids = self._tok.encode(_PREFIX, add_special_tokens=False)
        self._suffix_ids = self._tok.encode(_SUFFIX, add_special_tokens=False)
        logger.info("Qwen3-Reranker listo.")

    def unload_model(self) -> None:
        if self._model is None:
            return
        del self._model, self._tok
        self._model = None
        self._tok = None
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("Qwen3-Reranker descargado, VRAM liberada.")

    def rerank(
        self, query: str, results: list[ChunkSearchResult], k: int
    ) -> list[ChunkSearchResult]:
        if not results:
            return []
        if self._model is None:
            self.load_model()
        scores = self._score(query, [r.text or r.text_snippet for r in results])
        for r, s in zip(results, scores):
            r.score = round(float(s), 5)
        return sorted(results, key=lambda r: r.score, reverse=True)[:k]

    def _score(self, query: str, docs: list[str]) -> list[float]:
        out: list[float] = []
        budget = _MAX_LEN - len(self._prefix_ids) - len(self._suffix_ids)
        for i in range(0, len(docs), self._batch_size):
            batch = docs[i : i + self._batch_size]
            texts = [
                f"<Instruct>: {_INSTRUCTION}\n<Query>: {query}\n<Document>: {d}" for d in batch
            ]
            enc = self._tok(
                texts,
                add_special_tokens=False,
                truncation=True,
                max_length=budget,
                return_attention_mask=False,
            )["input_ids"]
            enc = [self._prefix_ids + ids + self._suffix_ids for ids in enc]
            padded = self._tok.pad({"input_ids": enc}, padding=True, return_tensors="pt").to(
                self._model.device
            )
            with torch.no_grad():
                logits = self._model(**padded).logits[:, -1, :]
            pair = torch.stack([logits[:, self._false_id], logits[:, self._true_id]], dim=1)
            probs = torch.softmax(pair.float(), dim=1)[:, 1]
            out.extend(probs.cpu().tolist())
        return out
