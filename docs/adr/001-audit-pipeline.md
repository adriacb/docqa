# ADR-001: Audit Document Pipeline Architecture

**Status:** Accepted  
**Date:** 2026-06-24  

---

## Context

We need to ingest heterogeneous audit reports (native PDFs and scanned documents, with charts and tables) into a queryable knowledge base where every answer is verifiable against its source page and coordinates.

The existing pipeline (ColQwen2 visual retrieval + pgvector `bit(128)[]` patch embeddings) is a valuable, working asset. The new audit pipeline must coexist with it under the same hexagonal architecture.

---

## Decision: Hybrid pipeline (new text/chunk path coexists with existing visual path)

We do **not** replace the existing ColQwen2 pipeline. The new audit pipeline adds:

- A **text/chunk retrieval path** (dense text embeddings + BM25, section-level chunks with full traceability).
- New **domain value objects** (`BBox`, `ElementType`, `ParsedElement`, `Chunk`, `ChunkSearchResult`, `SectionNode`).
- New **ports** (`DocumentTriager`, `DocumentParser`, `ChartDescriber`, `TextEmbedder`, `ChunkStore`, `HierarchyBuilder`).

Both paths share the same delivery layer (FastAPI) and the same Postgres/pgvector instance (different tables).

---

## Architecture mapping

```
kernel/model.py       ← BBox, ElementType, ParsedElement, Chunk, ChunkSearchResult, SectionNode
kernel/contracts.py   ← DocumentTriager, DocumentParser, ChartDescriber,
                        TextEmbedder, ChunkStore, HierarchyBuilder
adapters/parsers/     ← PyMuPDFParser (Phase 0), PaddleOCRParser / MinerUParser (Phase 1)
adapters/describers/  ← QwenChartDescriber (Phase 2)
adapters/chunkers/    ← FlatChunker (Phase 0), SectionChunker (Phase 1+)
adapters/stores/      ← PgVectorChunkStore (new table: chunks + text_embedding column)
adapters/hierarchy/   ← RuleBasedHierarchyBuilder (Phase 1)
pipeline/audit_ingest.py  ← AuditIngestPipeline (use case, orchestrates ports)
pipeline/audit_search.py  ← AuditSearchPipeline (use case: hybrid retrieval → rerank → cite)
```

---

## Invariants

1. **BBox is mandatory.** Every `ParsedElement` has a `BBox`. No element enters the system without page-coordinate traceability.
2. **Section path is the chunk ID.** Chunks are addressed by human-readable hierarchical path (e.g. `"Sec.3 › 3.2 › Hallazgos"`), not by opaque hashes.
3. **Figures and tables are first-class elements.** `ElementType.FIGURE` and `ElementType.TABLE` are never discarded — they carry `figure_ref` / `table_data` respectively.
4. **Numbers are validated.** Numeric values extracted from tables/figures are cross-checked; no figure is returned as ground truth from a VLM reading alone.
5. **Cascade, not brute force.** `DocumentTriager` classifies pages first; VLM-heavy components (`DocumentParser` with OCR, `ChartDescriber`) are called only on the pages that need them.

---

## Phase gates

| Phase | What is built | Exit criterion |
|-------|--------------|----------------|
| 0 | PyMuPDF native text → `ParsedElement` → `FlatChunker` → `PgVectorChunkStore` (Qwen3-Embedding-4B) | QA over native-text docs with page citation |
| 1 | VLM backbone parser → scanned pages + tables + bbox traceability. Two `DocumentParser` impls behind a `CascadeParser` (native→PyMuPDF, scanned→VLM): **ClaudeVisionParser** (API, validated end-to-end) and **PaddleOCRVLParser** (local, install-pending). Backbone selected by `VLM_PARSER_BACKBONE`. | Scanned docs ingested with correct bbox; table TEDS ≥ threshold |
| 2 | `ChartDescriber` (Qwen2.5-VL-7B, cascade: figure pages only) | Correct answers to figure-specific questions |
| 3 | `HierarchyBuilder` + cross-page section stitching | Section filter + page-range continuity across 200-page reports |
| 4 | Visual retrieval (ColQwen2 / Qwen3-VL-Embedding) — **optional** | Only if Phase 2 is insufficient for chart queries |
| 5 | Hybrid retrieval (BM25 + dense) + Qwen3-Reranker-4B + evaluation set + traceability UI | Golden set recall@k green; zero incorrect numeric answers |

Do **not** start a new phase before the previous one fails on a measurable criterion.

---

## Pending decisions

| Decision | Options | How to resolve |
|----------|---------|----------------|
| Backbone parser (Phase 1) | ClaudeVision (API) vs PaddleOCR-VL (local) vs MinerU2.5 | Both ClaudeVision + PaddleOCR-VL adapters built. ClaudeVision validated on the CIA scan; pick the local default by benchmarking table fidelity (TEDS) on real audit docs once PaddleOCR-VL is installed. |
| Self-hosted vs API (LLM for answers) | Local Qwen3-8B/32B vs Anthropic API | Compliance: if audit data cannot leave the perimeter → self-hosted; otherwise Anthropic API |
| Visual retrieval (Phase 4) | Enable or skip | Activate only if Phase 2 chart descriptions do not cover the question set |
| Hierarchy model | Rule-based (`RuleBasedHierarchyBuilder`) vs trained encoder | Start rule-based; train own model only if format variety justifies it |

---

## Rejected alternatives

- **Replace ColQwen2 with text-only pipeline**: rejected — visual retrieval is valuable for diagram-heavy pages and is already working.
- **Gemini API for parsing/description**: rejected — not in use (see security constraint). Only Anthropic API is approved.
- **Fixed-size chunking**: rejected — audit sections are the natural unit; fixed-size chunks break table and figure context.

---

## Consequences

- `kernel/model.py` and `kernel/contracts.py` grow but existing types/ports are **unchanged** (backward compatible).
- Existing adapters (`ColQwen2Embedder`, `PgVectorStore`, etc.) do **not** need modification for Phase 0.
- A new pgvector table (`chunks`) will be added alongside the existing pages table in `PgVectorStore`.
- The `AuditIngestPipeline` is a separate use case — it does not touch `IngestPipeline`.

---

## Status (implemented)

Pipeline end to end: `triage → cascade parse (PyMuPDF native / VLM scanned) →
boilerplate strip → figure description (opt-in) → outline + lineage (quality
gated) → section chunking with overlap → dense + multilingual BM25 → RRF →
Qwen3 reranker → cited answer`. The chat agent drives it with `search_documents`
(semantic) and `get_section` (structural).

| Phase | State |
|-------|-------|
| 0 — native text + chunks + hybrid + citation | ✅ |
| 1 — VLM backbone for scans (ClaudeVision validated; PaddleOCR-VL built, runtime-pending) | ✅ |
| 2 — figure/chart description (opt-in `AUDIT_DESCRIBE_FIGURES`) | ✅ |
| 3 — outline → lineage → section_path, quality-gated to flat; structural retrieval | ✅ |
| 5 — Qwen3 reranker + multilingual BM25 + golden-set eval | ✅ |
| 4 — visual retrieval for the text path | not needed so far |

**Measured baseline** (golden set, 18 questions over a native CV, a native
Spanish convocatoria and a scanned English book; k=3 + reranker): page-hit
**0.94**, MRR **0.89**. Structural `get_section` returns full section spans
(TRIBUNAL pp.6-9, ANEJO 2 pp.22-31). The sole miss is a two-column table
linearized as text (`bde-anejo2-parcial`) — needs structured table extraction,
not chunking. The quality gate sends weak-signal docs (scanned book, 48% anchor)
to flat rather than persisting a wrong tree.
