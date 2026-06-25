"""
Audit text-retrieval search pipeline (Phase 0).

Hybrid retrieval over the `chunks` index:
    dense (cosine) + BM25 (tsvector) → Reciprocal Rank Fusion → top-k.

Optional answer synthesis: feeds the top chunks to an LLM that must cite the
source page of every claim. Coexists with SearchPipeline (visual MaxSim path).
"""
from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from loguru import logger

from docqa.kernel.contracts import ChunkReranker, ChunkStore, TextEmbedder
from docqa.kernel.model import ChunkSearchResult, ElementType

_RRF_K = 60  # Reciprocal Rank Fusion damping constant (standard default)

_ANSWER_PROMPT = """\
Eres un asistente de auditoría. Responde la pregunta usando ÚNICAMENTE los \
fragmentos recuperados. Cita la página de origen de cada afirmación con el \
formato [doc · pág. N]. Si la respuesta no está en los fragmentos, dilo \
explícitamente; no inventes cifras.

PREGUNTA: {query}

FRAGMENTOS:
{context}

RESPUESTA (con citas [doc · pág. N]):"""


@runtime_checkable
class AnswerClient(Protocol):
    """Cliente LLM capaz de generar una respuesta larga a partir de un prompt."""

    def generate(self, prompt: str, max_tokens: int = 1024) -> str: ...


@dataclass
class AuditAnswer:
    answer: str
    sources: list[ChunkSearchResult] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)


class AuditSearchPipeline:
    def __init__(
        self,
        embedder: TextEmbedder,
        store: ChunkStore,
        answerer: AnswerClient | None = None,
        reranker: ChunkReranker | None = None,
        gpu_lock: "threading.Lock | None" = None,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._answerer = answerer
        self._reranker = reranker
        self._gpu_lock = gpu_lock if gpu_lock is not None else threading.Lock()

    # ------------------------------------------------------------------ #
    # Retrieval                                                           #
    # ------------------------------------------------------------------ #

    async def search(
        self,
        query: str,
        k: int = 8,
        *,
        doc_id: str | None = None,
        section_path: str | None = None,
        element_types: list[ElementType] | None = None,
        use_bm25: bool = True,
    ) -> tuple[list[ChunkSearchResult], dict[str, float]]:
        return await asyncio.to_thread(
            self._search_sync, query, k, doc_id, section_path, element_types, use_bm25
        )

    def _search_sync(
        self,
        query: str,
        k: int,
        doc_id: str | None,
        section_path: str | None,
        element_types: list[ElementType] | None,
        use_bm25: bool,
    ) -> tuple[list[ChunkSearchResult], dict[str, float]]:
        timings: dict[str, float] = {}
        t_all = time.perf_counter()

        # Oversample each retriever so fusion has signal beyond the final k.
        fetch = max(k * 4, 20)

        t0 = time.perf_counter()
        with self._gpu_lock:
            qvec = self._embedder.embed_query(query)
        timings["embed_ms"] = _ms(t0)

        t0 = time.perf_counter()
        dense = self._store.search(
            qvec, fetch, doc_id=doc_id, section_path=section_path, element_types=element_types
        )
        timings["dense_ms"] = _ms(t0)

        lexical: list[ChunkSearchResult] = []
        if use_bm25:
            t0 = time.perf_counter()
            lexical = self._store.search_bm25(
                query, fetch, doc_id=doc_id, section_path=section_path
            )
            timings["bm25_ms"] = _ms(t0)

        fused = _rrf_fuse(dense, lexical) if lexical else dense
        # With a reranker, keep a wider candidate pool for it to rescore; else top-k.
        candidates = fused[: max(k * 4, 20)] if self._reranker is not None else fused[:k]

        if self._reranker is not None and candidates:
            t0 = time.perf_counter()
            with self._gpu_lock:
                candidates = self._reranker.rerank(query, candidates, k)
            timings["rerank_ms"] = _ms(t0)

        timings["total_ms"] = _ms(t_all)
        logger.info(
            "Audit search → dense={} bm25={} rerank={} →{}",
            len(dense), len(lexical), self._reranker is not None, len(candidates),
        )
        return candidates, timings

    # ------------------------------------------------------------------ #
    # Answer synthesis                                                    #
    # ------------------------------------------------------------------ #

    async def answer(
        self,
        query: str,
        k: int = 8,
        *,
        doc_id: str | None = None,
    ) -> AuditAnswer:
        sources, timings = await self.search(query, k, doc_id=doc_id)
        if self._answerer is None:
            return AuditAnswer(
                answer="(Sin LLM configurado — solo recuperación.)",
                sources=sources,
                timings=timings,
            )
        if not sources:
            return AuditAnswer(
                answer="No se encontraron fragmentos relevantes para la pregunta.",
                sources=[],
                timings=timings,
            )

        prompt = _ANSWER_PROMPT.format(query=query, context=_format_context(sources))
        t0 = time.perf_counter()
        text = await asyncio.to_thread(self._answerer.generate, prompt)
        timings["answer_ms"] = _ms(t0)
        return AuditAnswer(answer=text.strip(), sources=sources, timings=timings)


# ---------------------------------------------------------------------- #
# Helpers                                                                 #
# ---------------------------------------------------------------------- #

def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


def _rrf_fuse(
    dense: list[ChunkSearchResult],
    lexical: list[ChunkSearchResult],
) -> list[ChunkSearchResult]:
    """Reciprocal Rank Fusion: score = Σ 1/(k + rank). Dedup by chunk_id."""
    scores: dict[str, float] = {}
    by_id: dict[str, ChunkSearchResult] = {}
    for ranked in (dense, lexical):
        for rank, r in enumerate(ranked):
            scores[r.chunk_id] = scores.get(r.chunk_id, 0.0) + 1.0 / (_RRF_K + rank)
            by_id.setdefault(r.chunk_id, r)
    fused = sorted(by_id.values(), key=lambda r: scores[r.chunk_id], reverse=True)
    for r in fused:
        r.score = round(scores[r.chunk_id], 5)  # surface the fusion score
    return fused


def _format_context(sources: list[ChunkSearchResult]) -> str:
    blocks: list[str] = []
    for r in sources:
        pages = f"pág. {r.page_first}" if r.page_first == r.page_last else f"págs. {r.page_first}-{r.page_last}"
        body = r.text or r.text_snippet  # full chunk text for the LLM, snippet as fallback
        blocks.append(f"[{r.doc_id} · {pages} · {r.section_path}]\n{body}")
    return "\n\n".join(blocks)
