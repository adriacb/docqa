"""
Evaluation endpoints — golden-set metrics over ALL retrieval methods.

Exposes the methodology of eval/run_eval.py to the UI (Benchmark + Playground):
runs each labelled question through every selected method, returns the ranked
results plus ground-truth metrics (page-hit / precision / recall / MRR) and an
optional LLM QA verdict. Reuses the in-process pipelines wired in app.state so
heavy models (rerankers, ColQwen2) are loaded once.

    GET  /eval/methods  — available method ids
    GET  /eval/golden   — the on-disk golden set (seed for UI labelling)
    POST /eval/run      — run questions × methods, return results + metrics
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from fastapi import APIRouter, Request

from docqa.api.schemas import (
    EvalAggRow,
    EvalGoldenItem,
    EvalMethodResult,
    EvalMetrics,
    EvalQuestion,
    EvalQuestionResult,
    EvalRetrievedItem,
    EvalRunRequest,
    EvalRunResponse,
)
from docqa.kernel.model import ChunkSearchResult
from docqa.pipeline.audit_search import AuditSearchPipeline
from docqa.pipeline.search import SearchPipeline

router = APIRouter(prefix="/eval", tags=["eval"])

# Method ids in display order. Text path + visual "old" path + structural.
METHODS = ["dense", "bm25", "hybrid", "hybrid+rerank", "visual", "visual+argus", "get_section"]
_TEXT_METHODS = {"dense", "bm25", "hybrid", "hybrid+rerank"}
_VISUAL_METHODS = {"visual", "visual+argus"}

GOLDEN_PATH = Path(__file__).resolve().parents[4] / "eval" / "golden_set.jsonl"

_JUDGE_PROMPT = """\
Eres un evaluador estricto. Compara la RESPUESTA del sistema con la RESPUESTA \
ESPERADA para la PREGUNTA. Devuelve SOLO un JSON: {{"verdict": "correct"|"partial"|"incorrect"}}.
- correct: cubre los hechos clave sin contradicciones ni invenciones.
- partial: parcialmente correcta o incompleta.
- incorrect: falta lo esencial, contradice, o inventa.

PREGUNTA: {question}
RESPUESTA ESPERADA: {expected}
RESPUESTA DEL SISTEMA: {actual}"""


# ------------------------------------------------------------------ #
# Metrics                                                            #
# ------------------------------------------------------------------ #

def _metrics(expected: list[int], ranked_pages: list[int], k: int | None) -> EvalMetrics:
    exp = set(expected)
    topk_list = ranked_pages[:k] if k else ranked_pages
    topk = set(topk_list)
    hit = 1.0 if exp & topk else 0.0
    recall = len(exp & topk) / len(exp) if exp else 0.0
    precision = (sum(1 for pg in topk_list if pg in exp) / len(topk_list)) if topk_list else 0.0
    mrr = 0.0
    for rank, pg in enumerate(ranked_pages, start=1):
        if pg in exp:
            mrr = 1.0 / rank
            break
    return EvalMetrics(page_hit=hit, recall=recall, precision=precision, mrr=mrr)


def _resolve_section(store, doc_id: str, needle: str) -> str | None:
    needle = (needle or "").strip().lower()
    best: str | None = None
    for sp in store.get_unique_sections(doc_id):
        base = sp.split(" › ")[0]
        if needle in base.lower() and (best is None or len(base) < len(best)):
            best = base
    return best


def _chunk_item(r: ChunkSearchResult, expected: set[int], kind: str) -> EvalRetrievedItem:
    return EvalRetrievedItem(
        doc_id=r.doc_id,
        filename=r.filename,
        page=r.page_first,
        page_last=r.page_last,
        score=round(r.score, 4),
        section_path=r.section_path,
        text_snippet=(r.text_snippet or "")[:240],
        kind=kind,
        relevant=r.page_first in expected,
    )


# ------------------------------------------------------------------ #
# Per-method retrieval                                               #
# ------------------------------------------------------------------ #

async def _run_text(
    method: str,
    q: EvalQuestion,
    k: int,
    *,
    chunk_store,
    pipe_plain: AuditSearchPipeline,
    pipe_rerank: AuditSearchPipeline,
) -> tuple[list[EvalRetrievedItem], list[int]]:
    exp = set(q.expected_pages)
    if method == "bm25":
        hits = await asyncio.to_thread(chunk_store.search_bm25, q.question, k, doc_id=q.doc_id)
    elif method == "dense":
        hits, _ = await pipe_plain.search(q.question, k, doc_id=q.doc_id, use_bm25=False)
    elif method == "hybrid":
        hits, _ = await pipe_plain.search(q.question, k, doc_id=q.doc_id, use_bm25=True)
    else:  # hybrid+rerank
        hits, _ = await pipe_rerank.search(q.question, k, doc_id=q.doc_id, use_bm25=True)
    hits = hits[:k]
    items = [_chunk_item(r, exp, "chunk") for r in hits]
    return items, [r.page_first for r in hits]


async def _run_visual(
    method: str, q: EvalQuestion, k: int, *, pipe_plain: SearchPipeline, pipe_argus: SearchPipeline
) -> tuple[list[EvalRetrievedItem], list[int]]:
    exp = set(q.expected_pages)
    pipe = pipe_argus if method == "visual+argus" else pipe_plain
    fetch = max(k, 10) if method == "visual+argus" else k
    results, _ = await pipe.execute_timed(q.question, fetch)
    # Scope to the question's document to avoid cross-doc page-number collisions.
    results = [r for r in results if r.doc_id == q.doc_id][:k]
    items = [
        EvalRetrievedItem(
            doc_id=r.doc_id,
            filename=r.filename,
            page=r.page_num,
            score=round(r.score, 4),
            kind="page",
            relevant=r.page_num in exp,
        )
        for r in results
    ]
    return items, [r.page_num for r in results]


def _run_section(q: EvalQuestion, *, chunk_store) -> tuple[list[EvalRetrievedItem], list[int]]:
    exp = set(q.expected_pages)
    base = _resolve_section(chunk_store, q.doc_id, q.section or q.question)
    if not base:
        return [], []
    hits = chunk_store.get_by_section(q.doc_id, base)
    items = [_chunk_item(r, exp, "section") for r in hits]
    pages = sorted({r.page_first for r in hits})
    return items, pages


# ------------------------------------------------------------------ #
# Routes                                                             #
# ------------------------------------------------------------------ #

@router.get("/methods", response_model=list[str], summary="Métodos de recuperación disponibles")
async def list_methods() -> list[str]:
    return METHODS


@router.get("/golden", response_model=list[EvalGoldenItem], summary="Golden set en disco (semilla)")
async def get_golden() -> list[EvalGoldenItem]:
    if not GOLDEN_PATH.is_file():
        return []
    out: list[EvalGoldenItem] = []
    for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            out.append(EvalGoldenItem(**json.loads(line)))
        except Exception:  # noqa: BLE001
            continue
    return out


@router.post("/run", response_model=EvalRunResponse, summary="Ejecutar preguntas × métodos con métricas")
async def run_eval(body: EvalRunRequest, request: Request) -> EvalRunResponse:
    state = request.app.state
    methods = [m for m in body.methods if m in METHODS]
    k = body.k

    # Text pipelines: one without reranker (dense/hybrid), one with (hybrid+rerank).
    answerer = getattr(state, "answerer", None)
    pipe_plain = AuditSearchPipeline(
        embedder=state.text_embedder, store=state.chunk_store,
        answerer=answerer, reranker=None, gpu_lock=state.gpu_lock,
    )
    pipe_rerank = AuditSearchPipeline(
        embedder=state.text_embedder, store=state.chunk_store,
        answerer=answerer, reranker=state.chunk_reranker, gpu_lock=state.gpu_lock,
    )
    # Visual pipelines reuse the loaded ColQwen2 + Argus; context expansion off
    # so page-hit reflects raw retrieval (mirrors eval/run_eval.py).
    vis_plain = SearchPipeline(
        model=state.embedder, store=state.store, reranker=None,
        context_expansion=False, gpu_lock=state.gpu_lock,
    )
    vis_argus = SearchPipeline(
        model=state.embedder, store=state.store, reranker=state.reranker,
        context_expansion=False, gpu_lock=state.gpu_lock,
    )

    results: list[EvalQuestionResult] = []
    # method -> running sums
    agg: dict[str, dict[str, float]] = {
        m: {"page_hit": 0.0, "precision": 0.0, "recall": 0.0, "mrr": 0.0,
            "latency": 0.0, "n": 0.0, "qa_pts": 0.0, "qa_n": 0.0}
        for m in methods
    }

    for q in body.questions:
        per_method: dict[str, EvalMethodResult] = {}
        for m in methods:
            t0 = time.perf_counter()
            try:
                if m in _TEXT_METHODS:
                    items, pages = await _run_text(
                        m, q, k, chunk_store=state.chunk_store,
                        pipe_plain=pipe_plain, pipe_rerank=pipe_rerank,
                    )
                elif m in _VISUAL_METHODS:
                    items, pages = await _run_visual(
                        m, q, k, pipe_plain=vis_plain, pipe_argus=vis_argus
                    )
                else:  # get_section
                    items, pages = _run_section(q, chunk_store=state.chunk_store)
                elapsed = round((time.perf_counter() - t0) * 1000, 1)
                # get_section returns a complete span; metric over all pages, not top-k.
                metric_k = None if m == "get_section" else k
                met = _metrics(q.expected_pages, pages, metric_k)

                verdict: str | None = None
                if body.judge and answerer is not None and m in _TEXT_METHODS and q.type != "section":
                    verdict = await _judge(m, q, k, answerer, pipe_plain, pipe_rerank)

                per_method[m] = EvalMethodResult(
                    method=m, items=items, metrics=met, elapsed_ms=elapsed, verdict=verdict
                )
                a = agg[m]
                a["page_hit"] += met.page_hit
                a["precision"] += met.precision
                a["recall"] += met.recall
                a["mrr"] += met.mrr
                a["latency"] += elapsed
                a["n"] += 1
                if verdict is not None:
                    a["qa_pts"] += 1.0 if verdict == "correct" else 0.5 if verdict == "partial" else 0.0
                    a["qa_n"] += 1
            except Exception as exc:  # noqa: BLE001
                elapsed = round((time.perf_counter() - t0) * 1000, 1)
                per_method[m] = EvalMethodResult(method=m, elapsed_ms=elapsed, error=str(exc))

        results.append(
            EvalQuestionResult(
                id=q.id, question=q.question, doc_id=q.doc_id, type=q.type,
                expected_pages=q.expected_pages, per_method=per_method,
            )
        )

    aggregate: dict[str, EvalAggRow] = {}
    for m, a in agg.items():
        n = a["n"] or 1
        aggregate[m] = EvalAggRow(
            page_hit=a["page_hit"] / n,
            precision=a["precision"] / n,
            recall=a["recall"] / n,
            mrr=a["mrr"] / n,
            qa=(a["qa_pts"] / a["qa_n"]) if a["qa_n"] else None,
            avg_latency_ms=a["latency"] / n,
            n=int(a["n"]),
        )

    return EvalRunResponse(k=k, methods=methods, results=results, aggregate=aggregate)


async def _judge(
    method: str, q: EvalQuestion, k: int, answerer,
    pipe_plain: AuditSearchPipeline, pipe_rerank: AuditSearchPipeline,
) -> str:
    pipe = pipe_rerank if method == "hybrid+rerank" else pipe_plain
    ans = await pipe.answer(q.question, k, doc_id=q.doc_id)
    raw = await asyncio.to_thread(
        answerer.generate,
        _JUDGE_PROMPT.format(question=q.question, expected=q.expected_answer, actual=ans.answer),
        128,
    )
    try:
        return json.loads(raw[raw.find("{"): raw.rfind("}") + 1]).get("verdict", "?")
    except Exception:  # noqa: BLE001
        return "?"
