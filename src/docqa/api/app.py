"""
FastAPI application factory.
"""
from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from docqa.adapters.answerers.anthropic import AnthropicAnswerer
from docqa.adapters.chunkers.section import SectionChunker
from docqa.adapters.describers.claude_chart import ClaudeChartDescriber
from docqa.adapters.embedders.colqwen2 import ColQwen2Embedder
from docqa.adapters.embedders.qwen3_text import Qwen3TextEmbedder
from docqa.adapters.extractors.anthropic_extractor import AnthropicExtractor
from docqa.adapters.loaders.pdf import PdfLoader
from docqa.adapters.parsers.cascade import CascadeParser, build_vlm_parser
from docqa.adapters.parsers.pymupdf import PyMuPDFParser, PyMuPDFTriager
from docqa.adapters.rerankers.argus import ArgusReranker
from docqa.adapters.rerankers.qwen3_reranker import Qwen3ChunkReranker
from docqa.adapters.routers.anthropic_router import AnthropicRouter
from docqa.adapters.stores.pgvector import PgVectorStore
from docqa.adapters.stores.pgvector_chunks import PgVectorChunkStore
from docqa.adapters.structure.hierarchy import LineageHierarchyBuilder
from docqa.adapters.structure.llm_outline import LlmOutlineExtractor
from docqa.api.jobs import JobStore
from docqa.api.sessions import build_session_store
from docqa.api.routes.audit import router as audit_router
from docqa.api.routes.chat import router as chat_router
from docqa.api.routes.documents import router as documents_router
from docqa.api.routes.eval import router as eval_router
from docqa.api.routes.experiments import router as experiments_router
from docqa.api.routes.search import router as search_router
from docqa.api.routes.stats import router as stats_router
from docqa.api.schemas import HealthResponse
from docqa.config import settings
from docqa.kernel.contracts import EmbeddingModel
from docqa.kernel.model import EmbeddedPage, Page
from docqa.pipeline.audit_ingest import AuditIngestPipeline
from docqa.pipeline.audit_search import AuditSearchPipeline
from docqa.pipeline.ingest import IngestPipeline, StructuredIngestPipeline


class _PinnedEmbedder(EmbeddingModel):
    """Wrapper que protege el embedder compartido de ser descargado por StructuredIngestPipeline."""

    def __init__(self, inner: ColQwen2Embedder) -> None:
        self._inner = inner

    def load_model(self) -> None:
        pass  # siempre cargado

    def unload_model(self) -> None:
        pass  # nunca se descarga desde un pipeline de ingesta

    def embed_pages(self, pages: list[Page]) -> list[EmbeddedPage]:
        return self._inner.embed_pages(pages)

    def embed_query(self, query: str) -> list[list[float]]:
        return self._inner.embed_query(query)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if torch.cuda.is_available():
        torch.zeros(1, device="cuda")

    loader = PdfLoader()
    embedder = ColQwen2Embedder()

    store = PgVectorStore()
    store.ensure_collection()

    reranker = ArgusReranker(
        renderer=PdfLoader(),
        docs_path=Path(settings.docs_path),
    )

    llm_router = AnthropicRouter() if settings.anthropic_api_key else None
    gpu_lock = threading.Lock()

    pinned = _PinnedEmbedder(embedder)

    app.state.embedder = embedder
    app.state.store = store
    app.state.reranker = reranker
    app.state.llm_router = llm_router
    app.state.gpu_lock = gpu_lock
    app.state.loader = loader
    app.state.ingest = IngestPipeline(loader=loader, model=pinned, store=store)
    app.state.structured_ingest = StructuredIngestPipeline(
        renderer=loader,
        extractor=AnthropicExtractor(),
        model=pinned,
        store=store,
    )
    app.state.job_store = JobStore()
    app.state.chat_sessions = build_session_store(settings)
    app.state.model_name = settings.model_name
    app.state.docs_path = Path(settings.docs_path)

    # --- Audit text/chunk pipeline (Phase 0) — coexists with the visual path ---
    chunk_store = PgVectorChunkStore()
    chunk_store.ensure_table()
    text_embedder = Qwen3TextEmbedder()  # lazy: loads VRAM on first use
    answerer = AnthropicAnswerer() if settings.anthropic_api_key else None
    app.state.answerer = answerer  # shared by /eval QA judge
    app.state.chunk_store = chunk_store
    app.state.text_embedder = text_embedder
    # Cascade: native pages → PyMuPDF, scanned pages → VLM backbone (config-selected).
    audit_parser = CascadeParser(native=PyMuPDFParser(), scanned=build_vlm_parser())
    # Phase 3 structure: outline extraction + hierarchy, with flat fallback inside the pipeline.
    outline = LlmOutlineExtractor() if settings.anthropic_api_key else None
    # Phase 2 figure description: opt-in via AUDIT_DESCRIBE_FIGURES.
    describer = (
        ClaudeChartDescriber()
        if settings.audit_describe_figures and settings.anthropic_api_key
        else None
    )
    app.state.audit_ingest = AuditIngestPipeline(
        triager=PyMuPDFTriager(),
        parser=audit_parser,
        chunker=SectionChunker(),
        embedder=text_embedder,
        store=chunk_store,
        outline_extractor=outline,
        hierarchy=LineageHierarchyBuilder() if outline else None,
        describer=describer,
    )
    app.state.chunk_reranker = Qwen3ChunkReranker()  # lazy: loads VRAM on first rerank
    app.state.audit_search = AuditSearchPipeline(
        embedder=text_embedder,
        store=chunk_store,
        answerer=answerer,
        reranker=app.state.chunk_reranker,
        gpu_lock=gpu_lock,
    )

    yield

    del app.state.embedder
    del app.state.reranker
    torch.cuda.empty_cache()


def create_app() -> FastAPI:
    app = FastAPI(
        title="DocQA — Multimodal RAG API",
        version="0.2.0",
        description="API para ingestar PDFs y búsqueda semántica con ColQwen2 + Argus.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(chat_router)
    app.include_router(documents_router)
    app.include_router(search_router)
    app.include_router(experiments_router)
    app.include_router(stats_router)
    app.include_router(audit_router)
    app.include_router(eval_router)

    @app.get("/health", response_model=HealthResponse, tags=["meta"])
    async def health() -> HealthResponse:
        return HealthResponse(model=app.state.model_name)

    return app


app = create_app()
