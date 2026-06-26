"""
Golden-set evaluation for the audit (text/chunk) retrieval pipeline.

Runs each labelled question through AuditSearchPipeline in-process and reports
retrieval metrics — the Phase 0 exit criterion is the page-hit rate.

Usage:
    uv run python -m eval.run_eval                  # retrieval metrics, k=8
    uv run python -m eval.run_eval --k 5
    uv run python -m eval.run_eval --doc acabello_2026
    uv run python -m eval.run_eval --judge          # + end-to-end answer grading (uses Anthropic)

Add questions by appending JSONL lines to eval/golden_set.jsonl:
    {"id","type","doc_id","question","expected_pages":[..],"expected_answer","notes"}
where type ∈ {semantic, structural, table, figure}.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

from docqa.adapters.answerers.anthropic import AnthropicAnswerer
from docqa.adapters.embedders.qwen3_text import Qwen3TextEmbedder
from docqa.adapters.stores.pgvector_chunks import PgVectorChunkStore
from docqa.config import settings
from docqa.pipeline.audit_search import AuditSearchPipeline

GOLDEN_PATH = Path(__file__).parent / "golden_set.jsonl"

_JUDGE_PROMPT = """\
Eres un evaluador estricto. Compara la RESPUESTA del sistema con la RESPUESTA \
ESPERADA para la PREGUNTA. Devuelve SOLO un JSON: {{"verdict": "correct"|"partial"|"incorrect", "reason": "<breve>"}}.
- correct: cubre los hechos clave de la esperada sin contradicciones ni invenciones.
- partial: parcialmente correcta o incompleta.
- incorrect: falta lo esencial, contradice, o inventa.

PREGUNTA: {question}
RESPUESTA ESPERADA: {expected}
RESPUESTA DEL SISTEMA: {actual}"""


@dataclass
class GoldenItem:
    id: str
    type: str
    doc_id: str
    question: str
    expected_pages: list[int]
    expected_answer: str
    notes: str | None = None
    section: str | None = None  # for type == "section": the section name to resolve


def load_golden(doc_filter: str | None) -> list[GoldenItem]:
    items: list[GoldenItem] = []
    for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        d = json.loads(line)
        if doc_filter and d.get("doc_id") != doc_filter:
            continue
        items.append(GoldenItem(**d))
    return items


def _retrieval_metrics(expected: list[int], ranked_pages: list[int], k: int | None = None) -> dict[str, float]:
    exp = set(expected)
    topk_list = ranked_pages[:k] if k else ranked_pages
    topk = set(topk_list)
    hit = 1.0 if exp & topk else 0.0
    recall = len(exp & topk) / len(exp) if exp else 0.0
    # precision@k: fraction of the top-k retrieved chunks whose page is relevant
    precision = (sum(1 for pg in topk_list if pg in exp) / len(topk_list)) if topk_list else 0.0
    mrr = 0.0
    for rank, pg in enumerate(ranked_pages, start=1):
        if pg in exp:
            mrr = 1.0 / rank
            break
    return {"page_hit": hit, "recall": recall, "precision": precision, "mrr": mrr}


def _resolve_section(store, doc_id: str, needle: str) -> str | None:
    """Mirror the chat get_section tool: shortest section base path containing the term."""
    needle = needle.strip().lower()
    best: str | None = None
    for sp in store.get_unique_sections(doc_id):
        base = sp.split(" › ")[0]
        if needle in base.lower() and (best is None or len(base) < len(best)):
            best = base
    return best


def _section_metrics(store, it: "GoldenItem") -> tuple[dict[str, float], list[int]]:
    base = _resolve_section(store, it.doc_id, it.section or it.question)
    if base is None:
        return {"page_hit": 0.0, "recall": 0.0, "mrr": 0.0}, []
    hits = store.get_by_section(it.doc_id, base)
    pages = sorted({h.page_first for h in hits})
    exp = set(it.expected_pages)
    got = set(pages)
    recall = len(exp & got) / len(exp) if exp else 0.0
    # precision-ish: fraction of returned pages that were expected (over-reach penalty)
    prec = len(exp & got) / len(got) if got else 0.0
    return {"page_hit": 1.0 if exp & got else 0.0, "recall": recall, "mrr": prec}, pages


async def evaluate(k: int, doc_filter: str | None, judge: bool, rerank: bool = False) -> None:
    items = load_golden(doc_filter)
    if not items:
        print("No golden items (check --doc filter / golden_set.jsonl).")
        return

    store = PgVectorChunkStore()
    embedder = Qwen3TextEmbedder()
    answerer = AnthropicAnswerer() if (judge and settings.anthropic_api_key) else None
    reranker = None
    if rerank:
        from docqa.adapters.rerankers.qwen3_reranker import Qwen3ChunkReranker

        reranker = Qwen3ChunkReranker()
    pipeline = AuditSearchPipeline(
        embedder=embedder, store=store, answerer=answerer, reranker=reranker
    )

    rows: list[tuple[GoldenItem, dict[str, float], str | None, list[int]]] = []
    agg = {"page_hit": 0.0, "recall": 0.0, "mrr": 0.0}
    judged = {"correct": 0, "partial": 0, "incorrect": 0}

    for it in items:
        if it.type == "section":
            # Structural retrieval via get_section resolution (mrr column = precision).
            m, ranked_pages = _section_metrics(store, it)
        else:
            results, _ = await pipeline.search(it.question, k, doc_id=it.doc_id)
            ranked_pages = [r.page_first for r in results]
            m = _retrieval_metrics(it.expected_pages, ranked_pages)
        for key in agg:
            agg[key] += m[key]

        verdict = None
        if it.type != "section" and answerer is not None:
            ans = await pipeline.answer(it.question, k, doc_id=it.doc_id)
            raw = await asyncio.to_thread(
                answerer.generate,
                _JUDGE_PROMPT.format(question=it.question, expected=it.expected_answer, actual=ans.answer),
                256,
            )
            try:
                verdict = json.loads(raw[raw.find("{"): raw.rfind("}") + 1]).get("verdict", "?")
            except Exception:
                verdict = "?"
            if verdict in judged:
                judged[verdict] += 1
        rows.append((it, m, verdict, ranked_pages))

    # ---- report (ASCII-only: Windows consoles are cp1252) ----
    bar = "-" * 72
    print(f"\nGolden-set eval | {len(items)} questions | k={k}\n" + bar)
    hdr = f"{'id':<22}{'type':<11}{'hit':>4}{'recall':>8}{'mrr':>6}  pages(exp->got)"
    if answerer:
        hdr += "  verdict"
    print(hdr)
    print(bar)
    for it, m, verdict, ranked_pages in rows:
        # dedup retrieved pages preserving rank order, trim for readability
        seen: list[int] = []
        for p in ranked_pages:
            if p not in seen:
                seen.append(p)
        results_note = f"{it.expected_pages}->{seen[:5]}"
        line = (
            f"{it.id:<22}{it.type:<11}"
            f"{'Y' if m['page_hit'] else '.':>4}{m['recall']:>8.2f}{m['mrr']:>6.2f}  {results_note}"
        )
        if answerer:
            line += f"  {verdict}"
        print(line)

    n = len(items)
    print(bar)
    print(
        f"{'MEAN':<25}{agg['page_hit']/n:>4.2f}{agg['recall']/n:>8.2f}{agg['mrr']/n:>6.2f}"
    )
    if answerer:
        print(f"\nAnswer grading: {judged}  "
              f"(accuracy={judged['correct']/n:.2f}, "
              f"non-incorrect={(judged['correct']+judged['partial'])/n:.2f})")


# ---------------------------------------------------------------------- #
# Ablation study: compare retrieval methods on the same golden set         #
# ---------------------------------------------------------------------- #

_ABLATION_CONFIGS = ["dense", "bm25", "hybrid", "hybrid+rerank"]


def _ensure_visual_ingest(vstore, embedder, doc_ids: set[str]) -> None:
    """Ingest golden docs into the visual (ColQwen2) index if missing."""
    from docqa.adapters.loaders.pdf import PdfLoader
    from docqa.pipeline.ingest import IngestPipeline

    existing = {d["doc_id"] for d in vstore.list_documents()}
    missing = doc_ids - existing
    if not missing:
        return
    pipe = IngestPipeline(loader=PdfLoader(), model=embedder, store=vstore)
    for doc_id in sorted(missing):
        pdf = Path(settings.docs_path) / f"{doc_id}.pdf"
        if not pdf.exists():
            print(f"  [visual] skip {doc_id}: {pdf} no existe")
            continue
        print(f"  [visual] ingestando {doc_id} con ColQwen2…")
        pipe.execute(str(pdf), doc_id=doc_id)


async def _visual_rows(items: list, k: int) -> dict[str, dict[str, float]]:
    """ColQwen2 (±Argus) retrieval over the visual index — the 'old' method."""
    from docqa.adapters.embedders.colqwen2 import ColQwen2Embedder
    from docqa.adapters.loaders.pdf import PdfLoader
    from docqa.adapters.rerankers.argus import ArgusReranker
    from docqa.adapters.stores.pgvector import PgVectorStore

    ve = ColQwen2Embedder()
    vstore = PgVectorStore()
    vstore.ensure_collection()
    _ensure_visual_ingest(vstore, ve, {it.doc_id for it in items})
    argus = ArgusReranker(renderer=PdfLoader(), docs_path=Path(settings.docs_path))

    out: dict[str, dict[str, float]] = {}
    for cfg in ["visual", "visual+argus"]:
        agg = {"page_hit": 0.0, "precision": 0.0, "recall": 0.0, "mrr": 0.0}
        for it in items:
            qv = await asyncio.to_thread(ve.embed_query, it.question)
            fetch = max(k, 10) if cfg == "visual+argus" else k
            res = await asyncio.to_thread(vstore.search, qv, fetch)
            if cfg == "visual+argus":
                res = await asyncio.to_thread(argus.rerank, it.question, res, k)
            pages = [r.page_num for r in res][:k]
            m = _retrieval_metrics(it.expected_pages, pages, k)
            for key in agg:
                agg[key] += m[key]
        out[cfg] = {key: agg[key] / len(items) for key in agg}
    return out


async def ablate(k: int, doc_filter: str | None, judge: bool, visual: bool = False) -> None:
    """Run the golden set under each retrieval config; report P/R/MRR (+ QA)."""
    items = [it for it in load_golden(doc_filter) if it.type != "section"]
    if not items:
        print("No golden items.")
        return

    store = PgVectorChunkStore()
    embedder = Qwen3TextEmbedder()
    from docqa.adapters.rerankers.qwen3_reranker import Qwen3ChunkReranker

    reranker = Qwen3ChunkReranker()  # loaded once, used only by the rerank config
    answerer = AnthropicAnswerer() if (judge and settings.anthropic_api_key) else None

    table: dict[str, dict[str, float]] = {}
    for cfg in _ABLATION_CONFIGS:
        rk = reranker if cfg == "hybrid+rerank" else None
        pipe = AuditSearchPipeline(embedder=embedder, store=store, answerer=answerer, reranker=rk)
        agg = {"page_hit": 0.0, "precision": 0.0, "recall": 0.0, "mrr": 0.0}
        judged = {"correct": 0, "partial": 0, "incorrect": 0}
        for it in items:
            if cfg == "bm25":
                hits = await asyncio.to_thread(
                    store.search_bm25, it.question, k, doc_id=it.doc_id
                )
                pages = [h.page_first for h in hits]
            else:
                results, _ = await pipe.search(
                    it.question, k, doc_id=it.doc_id, use_bm25=(cfg != "dense")
                )
                pages = [r.page_first for r in results]
            m = _retrieval_metrics(it.expected_pages, pages, k)
            for key in agg:
                agg[key] += m[key]
            if answerer is not None:
                ans = await pipe.answer(it.question, k, doc_id=it.doc_id)
                raw = await asyncio.to_thread(
                    answerer.generate,
                    _JUDGE_PROMPT.format(question=it.question, expected=it.expected_answer, actual=ans.answer),
                    256,
                )
                try:
                    v = json.loads(raw[raw.find("{"): raw.rfind("}") + 1]).get("verdict", "?")
                except Exception:
                    v = "?"
                if v in judged:
                    judged[v] += 1
        n = len(items)
        row = {key: agg[key] / n for key in agg}
        if answerer is not None:
            row["qa"] = (judged["correct"] + 0.5 * judged["partial"]) / n
        table[cfg] = row

    if visual:
        print("\n[visual] preparando índice ColQwen2…")
        table.update(await _visual_rows(items, k))

    # ---- report ----
    bar = "-" * 72
    qa_col = "    QA" if answerer else ""
    print(f"\nAblation study | {len(items)} questions | k={k}\n" + bar)
    print(f"{'config':<18}{'hit':>6}{'prec':>7}{'recall':>8}{'mrr':>6}{qa_col}")
    print(bar)
    for cfg, r in table.items():
        line = f"{cfg:<18}{r['page_hit']:>6.2f}{r['precision']:>7.2f}{r['recall']:>8.2f}{r['mrr']:>6.2f}"
        if answerer and "qa" in r:
            line += f"{r['qa']:>6.2f}"
        print(line)
    print(bar)
    print("hit=page-hit@k · prec=precision@k · QA=correct+0.5*partial (LLM judge)")

    # ---- structural comparison: hierarchy (get_section) vs semantic on section Qs ----
    sec_items = [it for it in load_golden(doc_filter) if it.type == "section"]
    if sec_items:
        sem_pipe = AuditSearchPipeline(embedder=embedder, store=store, reranker=reranker)
        print(f"\nStructural comparison | {len(sec_items)} section questions | k={k}\n" + bar)
        print(f"{'question':<22}{'method':<16}{'recall':>8}{'pages':>22}")
        print(bar)
        for it in sec_items:
            base = _resolve_section(store, it.doc_id, it.section or it.question)
            struct_pages = sorted({h.page_first for h in store.get_by_section(it.doc_id, base)}) if base else []
            sem_res, _ = await sem_pipe.search(it.question, k, doc_id=it.doc_id)
            sem_pages = sorted({r.page_first for r in sem_res})
            exp = set(it.expected_pages)
            for method, pages in [("get_section", struct_pages), ("hybrid+rerank", sem_pages)]:
                rec = len(exp & set(pages)) / len(exp) if exp else 0.0
                print(f"{it.id:<22}{method:<16}{rec:>8.2f}{str(pages[:6]):>22}")
        print(bar)


async def _main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--doc", type=str, default=None, help="filter to one doc_id")
    ap.add_argument("--judge", action="store_true", help="grade answers with an LLM (uses Anthropic)")
    ap.add_argument("--rerank", action="store_true", help="apply the Qwen3 chunk reranker")
    ap.add_argument("--ablate", action="store_true", help="ablation study across retrieval configs")
    ap.add_argument("--visual", action="store_true", help="include ColQwen2 visual retrieval (old method)")
    args = ap.parse_args()
    if args.ablate:
        await ablate(args.k, args.doc, args.judge, args.visual)
    else:
        await evaluate(args.k, args.doc, args.judge, args.rerank)


if __name__ == "__main__":
    asyncio.run(_main())
