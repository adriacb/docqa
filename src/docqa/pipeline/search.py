import asyncio
import json
import threading
import time
from typing import Any, Protocol, runtime_checkable

from loguru import logger

from docqa.kernel.contracts import EmbeddingModel, Reranker, VectorStore
from docqa.kernel.model import SearchResult

_ROUTER_PROMPT = """\
You are an AI query router for a vector database.
Your job is to extract the semantic search query and map any requested filters \
to the EXACT available metadata sections.

AVAILABLE SECTIONS:
{valid_sections}

USER INPUT: "{user_input}"

RULES:
1. Extract the core semantic query (what the user actually wants to know, ignoring filter words).
2. If the user mentions a specific section, part, or chapter, map it to the \
closest EXACT match from the AVAILABLE SECTIONS list.
3. If no specific section is implied, return null for the filter.

Return ONLY a valid JSON object with no markdown:
{{"semantic_query": "<core topic>", "exact_section_filter": "<Exact String from Available Sections or null>"}}
"""


@runtime_checkable
class LLMRouter(Protocol):
    """Interfaz mínima que debe cumplir cualquier cliente LLM usado como router."""

    def generate(self, prompt: str) -> str:
        """Envía el prompt y devuelve la respuesta como string."""
        ...


class SearchPipeline:
    """
    Orquesta la búsqueda semántica HiSemRAG con Self-Querying Router opcional.

    Sin router (llm_client=None):
        query cruda → ColQwen2 embed → Qdrant MaxSim

    Con router (llm_client=<LLMRouter>):
        query cruda → LLM extrae (semantic_query, section_filter exacto) →
        ColQwen2 embed → Qdrant MaxSim con filtro de payload

    threading.Lock garantiza un solo forward pass en la GPU a la vez.
    """

    def __init__(
        self,
        model: EmbeddingModel,
        store: VectorStore,
        llm_client: LLMRouter | None = None,
        reranker: Reranker | None = None,
        context_expansion: bool = True,
        gpu_lock: "threading.Lock | None" = None,
    ) -> None:
        self._model = model
        self._store = store
        self._llm_client = llm_client
        self._reranker = reranker
        self._context_expansion = context_expansion
        self._gpu_lock = gpu_lock if gpu_lock is not None else threading.Lock()

    async def execute(self, raw_query: str, k: int = 3) -> list[SearchResult]:
        """Entrypoint público asíncrono. GPU/IO en thread pool."""
        return await asyncio.to_thread(self._execute_sync, raw_query, k)  # type: ignore[arg-type]

    async def execute_timed(
        self, raw_query: str, k: int = 3
    ) -> tuple[list[SearchResult], dict[str, float]]:
        """Como execute() pero además devuelve timings por etapa (en ms)."""
        timings: dict[str, float] = {}
        results = await asyncio.to_thread(self._execute_sync, raw_query, k, timings)  # type: ignore[arg-type]
        return results, timings

    def _execute_sync(
        self, raw_query: str, k: int, timings: dict[str, float] | None = None
    ) -> list[SearchResult]:
        def _mark(stage: str, t0: float) -> float:
            now = time.perf_counter()
            if timings is not None:
                timings[stage] = round((now - t0) * 1000, 1)
            return now

        t_all = time.perf_counter()

        # 1. Traducción de intención (Self-Querying)
        t0 = time.perf_counter()
        semantic_query, section_filter = self._translate_query(raw_query)
        _mark("router_ms", t0)
        logger.info(
            "Router → semantic_query={!r}  section_filter={!r}",
            semantic_query, section_filter,
        )

        # 2. Embedding en GPU (protegido por lock)
        t0 = time.perf_counter()
        with self._gpu_lock:
            query_vectors = self._model.embed_query(semantic_query)
        _mark("embed_ms", t0)

        # 3. Búsqueda híbrida inicial (MaxSim + filtro de payload)
        t0 = time.perf_counter()
        initial_hits = self._store.search(query_vectors, k, section_filter)
        _mark("search_ms", t0)

        # 4. Context Expansion (opcional): por cada sección única encontrada,
        #    recuperamos TODAS sus páginas para dar contexto completo.
        t0 = time.perf_counter()
        deduped: dict[tuple[str, int], SearchResult] = {}

        if not self._context_expansion:
            for hit in initial_hits:
                deduped[(hit.doc_id, hit.page_num)] = hit
        else:
            seen_sections: set[str] = set()
            hit_scores = {(h.doc_id, h.page_num): h.score for h in initial_hits}

            for hit in initial_hits:
                secciones: list[str] = hit.metadata.get("secciones", [])
                if not secciones:
                    deduped[(hit.doc_id, hit.page_num)] = hit
                    continue

                section_path = secciones[-1]
                if section_path in seen_sections:
                    continue
                seen_sections.add(section_path)

                pages = self._store.get_pages_by_section(section_path)
                pages.sort(key=lambda p: p.page_num)

                logger.debug(
                    "Context expansion: sección={!r}  páginas={}",
                    section_path, [p.page_num for p in pages],
                )

                for page in pages:
                    key = (page.doc_id, page.page_num)
                    if key in deduped and deduped[key].score > 0:
                        continue
                    page.score = hit_scores.get(key, 0.0)
                    deduped[key] = page

        expanded = list(deduped.values())
        _mark("expand_ms", t0)

        if self._reranker is not None:
            t0 = time.perf_counter()
            with self._gpu_lock:
                reranked = self._reranker.rerank(semantic_query, expanded, k)
            _mark("rerank_ms", t0)
            _mark("total_ms", t_all)
            return reranked

        # Sin reranker: ordenar por score desc y truncar a k
        expanded.sort(key=lambda r: r.score, reverse=True)
        _mark("total_ms", t_all)
        return expanded[:k]

    def _translate_query(self, raw_query: str) -> tuple[str, str | None]:
        """
        Usa el LLM router para separar la query semántica del filtro de sección.
        Si no hay router configurado, devuelve la query sin filtro (fallback).
        """
        if self._llm_client is None:
            return raw_query, None

        valid_sections = self._store.get_unique_sections()
        if not valid_sections:
            logger.warning("get_unique_sections() devolvió lista vacía — sin filtro.")
            return raw_query, None

        prompt = _ROUTER_PROMPT.format(
            valid_sections="\n".join(f"  - {s}" for s in valid_sections),
            user_input=raw_query,
        )

        try:
            response_text = self._llm_client.generate(prompt)
            data = json.loads(response_text)
            semantic_query = str(data.get("semantic_query") or raw_query).strip() or raw_query
            section_filter = data.get("exact_section_filter") or None
            # Validar que el filtro existe en el menú (evita alucinaciones del LLM)
            if section_filter and section_filter not in valid_sections:
                logger.warning(
                    "El router propuso un filtro que no existe en Qdrant: {!r} — ignorado.",
                    section_filter,
                )
                section_filter = None
            return semantic_query, section_filter
        except Exception as exc:  # noqa: BLE001
            logger.error("Fallo en el LLM Router: {} — fallback sin filtro.", exc)
            return raw_query, None
