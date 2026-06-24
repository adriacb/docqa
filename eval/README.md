# Golden-set evaluation

Measures the audit (text/chunk) retrieval pipeline against labelled questions.
The Phase 0 exit criterion (ADR-001) is the **page-hit rate**: does the cited
source page appear in the top-k retrieved chunks.

## Run

```bash
uv run python -m eval.run_eval                 # retrieval metrics, k=8
uv run python -m eval.run_eval --k 5
uv run python -m eval.run_eval --doc <doc_id>  # filter to one document
uv run python -m eval.run_eval --judge         # + end-to-end answer grading (uses Anthropic)
```

Requires Postgres up and the questioned docs already ingested via `/audit/ingest`.
The runner builds the pipeline in-process (loads Qwen3 embedder into VRAM); the
API server does **not** need to be running.

## Metrics

| Metric | Meaning |
|--------|---------|
| `page_hit` | 1 if any expected page is in the top-k retrieved chunks |
| `recall`   | fraction of expected pages retrieved |
| `mrr`      | reciprocal rank of the first correct page |
| verdict (`--judge`) | LLM grades the generated answer: correct / partial / incorrect |

> Note: `recall@k` is only discriminating when `k` ≪ document pages. A 3-page doc
> with `k=5` retrieves everything, so trust `mrr` (and the judge) there.

## Adding questions

Append JSONL lines to [`golden_set.jsonl`](golden_set.jsonl):

```json
{"id": "q-id", "type": "semantic", "doc_id": "<doc>", "question": "...",
 "expected_pages": [3], "expected_answer": "...", "notes": null}
```

`type` ∈ `semantic` (vector search), `structural` (metadata/section filter),
`table`, `figure`. Aim for the mix described in ADR-001 §10: a few of each, with
the source page hand-verified.
