"use client";

import { useMemo, useState } from "react";
import {
  fetchGolden,
  runEval,
  EVAL_METHODS,
  type EvalQuestion,
  type EvalRunResponse,
  type EvalMethodResult,
} from "@/lib/api";
import { useEvalDatasets, useEvalRuns, type SavedEvalRun } from "@/lib/storage";
import {
  BarChart3,
  Play,
  Save,
  Trash2,
  History,
  ChevronDown,
  ChevronRight,
  Database,
  Plus,
  Download,
  CheckCircle2,
  Circle,
} from "lucide-react";
import {
  Page,
  PageHeader,
  Card,
  Button,
  Slider,
  Toggle,
  Badge,
  ErrorBanner,
  EmptyState,
  cn,
} from "@/components/ui";

const Q_TYPES = ["semantic", "structural", "table", "figure", "section"];

function uid() {
  return Math.random().toString(36).slice(2, 8);
}

function emptyQuestion(): EvalQuestion {
  return { id: uid(), doc_id: "", question: "", expected_pages: [], type: "semantic" };
}

function parsePages(s: string): number[] {
  return s
    .split(/[,\s]+/)
    .map((x) => parseInt(x, 10))
    .filter((n) => Number.isFinite(n));
}

// best value per metric column (max, except latency=min)
function bestVal(rows: [string, number][], min = false): number {
  const vals = rows.map(([, v]) => v).filter((v) => Number.isFinite(v));
  if (!vals.length) return NaN;
  return min ? Math.min(...vals) : Math.max(...vals);
}

export default function BenchmarkPage() {
  const { datasets, create: createDataset, remove: removeDataset } = useEvalDatasets();
  const { runs: savedRuns, save: saveRun, remove: removeRun } = useEvalRuns();

  const [questions, setQuestions] = useState<EvalQuestion[]>([emptyQuestion()]);
  const [datasetName, setDatasetName] = useState("");
  const [methods, setMethods] = useState<Set<string>>(new Set(["hybrid", "hybrid+rerank", "visual+argus"]));
  const [k, setK] = useState(5);
  const [judge, setJudge] = useState(false);
  const [resp, setResp] = useState<EvalRunResponse | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [showHistory, setShowHistory] = useState(false);

  const validQuestions = useMemo(
    () => questions.filter((q) => q.question.trim() && q.doc_id.trim()),
    [questions]
  );

  function patchQuestion(id: string, patch: Partial<EvalQuestion>) {
    setQuestions((prev) => prev.map((q) => (q.id === id ? { ...q, ...patch } : q)));
  }

  function toggleMethod(m: string) {
    setMethods((prev) => {
      const n = new Set(prev);
      n.has(m) ? n.delete(m) : n.add(m);
      return n;
    });
  }

  async function loadGolden() {
    setError(null);
    try {
      const golden = await fetchGolden();
      setQuestions(
        golden.map((g) => ({
          id: g.id || uid(),
          doc_id: g.doc_id,
          question: g.question,
          expected_pages: g.expected_pages,
          type: g.type,
          section: g.section ?? null,
          expected_answer: g.expected_answer,
        }))
      );
      setDatasetName("Golden set");
    } catch (err) {
      setError(String(err));
    }
  }

  async function run() {
    if (!validQuestions.length || methods.size === 0) return;
    setRunning(true);
    setError(null);
    setResp(null);
    try {
      const ordered = EVAL_METHODS.filter((m) => methods.has(m));
      const res = await runEval({ questions: validQuestions, methods: ordered, k, judge });
      setResp(res);
    } catch (err) {
      setError(String(err));
    } finally {
      setRunning(false);
    }
  }

  function handleSaveDataset() {
    const name = prompt("Nombre del dataset:", datasetName || "Dataset");
    if (name) createDataset(name, validQuestions);
  }

  function handleSaveRun() {
    if (!resp) return;
    const name = prompt("Nombre del run:", `${datasetName || "Run"} · ${new Date().toLocaleString()}`);
    if (!name) return;
    saveRun({ name, datasetName: datasetName || "—", response: resp });
  }

  function loadSavedRun(run: SavedEvalRun) {
    setResp(run.response);
    setDatasetName(run.datasetName);
    setShowHistory(false);
  }

  const aggRows = useMemo(() => {
    if (!resp) return [];
    return EVAL_METHODS.filter((m) => resp.aggregate[m]).map((m) => ({ method: m, ...resp.aggregate[m] }));
  }, [resp]);

  const bestHit = bestVal(aggRows.map((r) => [r.method, r.page_hit]));
  const bestPrec = bestVal(aggRows.map((r) => [r.method, r.precision]));
  const bestRecall = bestVal(aggRows.map((r) => [r.method, r.recall]));
  const bestMrr = bestVal(aggRows.map((r) => [r.method, r.mrr]));
  const bestQa = bestVal(aggRows.map((r) => [r.method, r.qa ?? NaN]));
  const bestLat = bestVal(aggRows.map((r) => [r.method, r.avg_latency_ms]), true);

  return (
    <Page width="wide">
      <PageHeader
        icon={BarChart3}
        title="Benchmark"
        subtitle="Evalúa los métodos de recuperación contra verdad-terreno: precision · recall · MRR · QA"
        actions={
          <>
            <Button variant="outline" size="sm" onClick={() => setShowHistory((v) => !v)}>
              <History size={14} /> Historial ({savedRuns.length})
            </Button>
            <Button variant="outline" size="sm" onClick={handleSaveRun} disabled={!resp}>
              <Save size={14} /> Guardar run
            </Button>
          </>
        }
      />

      {showHistory && (
        <Card className="p-3 mb-4">
          {savedRuns.length === 0 ? (
            <p className="text-sm text-faint">No hay runs guardados todavía.</p>
          ) : (
            <div className="space-y-1.5">
              {savedRuns.map((run) => (
                <div key={run.id} className="flex items-center gap-3 rounded-lg px-3 py-2 hover:bg-surface-2 group">
                  <History size={14} className="text-faint" />
                  <button onClick={() => loadSavedRun(run)} className="flex-1 text-left min-w-0">
                    <p className="text-sm text-fg truncate">{run.name}</p>
                    <p className="text-[11px] text-faint">
                      {run.response.results.length} preguntas · {run.response.methods.length} métodos ·{" "}
                      {new Date(run.createdAt).toLocaleDateString()}
                    </p>
                  </button>
                  <button
                    onClick={() => removeRun(run.id)}
                    className="text-faint hover:text-danger opacity-0 group-hover:opacity-100 transition"
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              ))}
            </div>
          )}
        </Card>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-[1fr_300px] gap-4 mb-6 items-start">
        {/* Question editor */}
        <Card className="p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <label className="text-sm font-medium text-fg">Preguntas etiquetadas</label>
            <div className="flex items-center gap-2">
              <span className="text-[11px] text-faint">{validQuestions.length} válidas</span>
              <Button variant="outline" size="sm" onClick={loadGolden}>
                <Download size={13} /> Golden set
              </Button>
            </div>
          </div>

          <div className="space-y-2 max-h-[340px] overflow-y-auto pr-1">
            {questions.map((q) => (
              <div key={q.id} className="rounded-lg border border-line bg-surface-2 p-2.5 space-y-2">
                <div className="flex gap-2">
                  <input
                    value={q.question}
                    onChange={(e) => patchQuestion(q.id, { question: e.target.value })}
                    placeholder="Pregunta…"
                    className="flex-1 bg-surface border border-line rounded px-2 py-1 text-xs text-fg placeholder-faint focus:outline-none focus:border-accent/50"
                  />
                  <button
                    onClick={() => setQuestions((prev) => prev.filter((x) => x.id !== q.id))}
                    className="text-faint hover:text-danger flex-shrink-0"
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
                <div className="grid grid-cols-[1fr_1fr_auto] gap-2">
                  <input
                    value={q.doc_id}
                    onChange={(e) => patchQuestion(q.id, { doc_id: e.target.value })}
                    placeholder="doc_id"
                    className="bg-surface border border-line rounded px-2 py-1 text-[11px] font-mono text-muted placeholder-faint focus:outline-none focus:border-accent/50"
                  />
                  <input
                    defaultValue={q.expected_pages.join(", ")}
                    onChange={(e) => patchQuestion(q.id, { expected_pages: parsePages(e.target.value) })}
                    placeholder="páginas esperadas (1, 2…)"
                    className="bg-surface border border-line rounded px-2 py-1 text-[11px] text-muted placeholder-faint focus:outline-none focus:border-accent/50"
                  />
                  <select
                    value={q.type}
                    onChange={(e) => patchQuestion(q.id, { type: e.target.value })}
                    className="bg-surface border border-line rounded px-1.5 py-1 text-[11px] text-muted focus:outline-none"
                  >
                    {Q_TYPES.map((t) => (
                      <option key={t} value={t}>
                        {t}
                      </option>
                    ))}
                  </select>
                </div>
                {q.type === "section" && (
                  <input
                    defaultValue={q.section ?? ""}
                    onChange={(e) => patchQuestion(q.id, { section: e.target.value })}
                    placeholder="nombre de la sección a resolver (p. ej. TRIBUNAL)"
                    className="w-full bg-surface border border-line rounded px-2 py-1 text-[11px] text-muted placeholder-faint focus:outline-none focus:border-accent/50"
                  />
                )}
              </div>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Button variant="ghost" size="sm" onClick={() => setQuestions((prev) => [...prev, emptyQuestion()])}>
              <Plus size={13} /> Pregunta
            </Button>
            <Button variant="outline" size="sm" onClick={handleSaveDataset} disabled={!validQuestions.length}>
              <Save size={13} /> Guardar dataset
            </Button>
          </div>
        </Card>

        {/* Methods + config */}
        <div className="space-y-4">
          <Card className="p-4 space-y-2">
            <div className="flex items-center gap-1.5 text-sm font-medium text-fg mb-1">
              <Database size={14} className="text-faint" /> Datasets
            </div>
            {datasets.length === 0 ? (
              <p className="text-[11px] text-faint">Guarda preguntas etiquetadas como dataset reutilizable.</p>
            ) : (
              <div className="space-y-1">
                {datasets.map((ds) => (
                  <div key={ds.id} className="flex items-center gap-2 group">
                    <button
                      onClick={() => {
                        setQuestions(ds.items.map((it) => ({ ...it, id: it.id || uid() })));
                        setDatasetName(ds.name);
                      }}
                      className="flex-1 text-left text-xs text-muted hover:text-fg truncate"
                    >
                      {ds.name} <span className="text-faint">({ds.items.length})</span>
                    </button>
                    <button
                      onClick={() => removeDataset(ds.id)}
                      className="text-faint hover:text-danger opacity-0 group-hover:opacity-100 transition"
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </Card>

          <Card className="p-4 space-y-3">
            <p className="text-sm font-medium text-fg">Métodos</p>
            <div className="flex flex-wrap gap-1.5">
              {EVAL_METHODS.map((m) => (
                <button
                  key={m}
                  onClick={() => toggleMethod(m)}
                  className={cn(
                    "text-[11px] px-2.5 py-1 rounded-full border transition-colors font-mono",
                    methods.has(m)
                      ? "border-accent/50 bg-accent-soft text-accent-hi"
                      : "border-line text-muted hover:text-fg"
                  )}
                >
                  {m}
                </button>
              ))}
            </div>
            <div className="flex items-center justify-between pt-1">
              <Slider label="Top-K" min={1} max={15} value={k} onChange={setK} />
            </div>
            <Toggle label="Juez QA (LLM)" value={judge} onChange={setJudge} hint="Genera respuesta y la evalúa con Anthropic (más lento)" />
          </Card>

          <Button
            onClick={run}
            loading={running}
            disabled={!validQuestions.length || methods.size === 0}
            className="w-full"
          >
            {!running && <Play size={15} />}
            {running ? "Evaluando…" : `Evaluar (${validQuestions.length}×${methods.size})`}
          </Button>
        </div>
      </div>

      {error && <ErrorBanner message={error} />}

      {!resp && !running && !error && (
        <EmptyState
          icon={BarChart3}
          title="Sin evaluación todavía"
          hint="Carga el golden set o etiqueta preguntas, elige métodos y evalúa"
        />
      )}

      {/* Aggregate metrics */}
      {aggRows.length > 0 && (
        <Card className="overflow-hidden mb-6">
          <div className="px-4 py-2.5 border-b border-line flex items-center justify-between">
            <p className="text-sm font-medium text-fg">Métricas agregadas</p>
            <p className="text-[11px] text-faint">
              {resp!.results.length} preguntas · k={resp!.k} · mejor valor en verde
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-faint border-b border-line text-xs">
                  <th className="px-4 py-2 font-medium">Método</th>
                  <th className="px-3 py-2 font-medium" title="¿algún resultado top-k cae en página esperada?">hit@k</th>
                  <th className="px-3 py-2 font-medium" title="fracción de top-k que son relevantes">prec@k</th>
                  <th className="px-3 py-2 font-medium" title="fracción de páginas esperadas recuperadas">recall</th>
                  <th className="px-3 py-2 font-medium" title="mean reciprocal rank">MRR</th>
                  <th className="px-3 py-2 font-medium" title="correct + 0.5·partial (juez LLM)">QA</th>
                  <th className="px-3 py-2 font-medium">latencia</th>
                </tr>
              </thead>
              <tbody>
                {aggRows.map((r) => (
                  <tr key={r.method} className="border-b border-line/50 last:border-0 hover:bg-surface-2">
                    <td className="px-4 py-2.5 text-fg font-mono text-xs">{r.method}</td>
                    <MetricCell v={r.page_hit} best={r.page_hit === bestHit} />
                    <MetricCell v={r.precision} best={r.precision === bestPrec} />
                    <MetricCell v={r.recall} best={r.recall === bestRecall} />
                    <MetricCell v={r.mrr} best={r.mrr === bestMrr} />
                    {r.qa != null ? (
                      <MetricCell v={r.qa} best={r.qa === bestQa} />
                    ) : (
                      <td className="px-3 py-2.5 text-faint">—</td>
                    )}
                    <td className="px-3 py-2.5">
                      <span className={cn("tabular-nums text-xs", r.avg_latency_ms === bestLat ? "text-ok font-medium" : "text-muted")}>
                        {r.avg_latency_ms.toFixed(0)} ms
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {/* Per-question drilldown */}
      {resp && resp.results.length > 0 && (
        <div className="space-y-2">
          <p className="text-sm font-medium text-fg">Detalle por pregunta</p>
          {resp.results.map((row) => {
            const open = expanded.has(row.id);
            return (
              <Card key={row.id} className="overflow-hidden">
                <button
                  onClick={() =>
                    setExpanded((prev) => {
                      const n = new Set(prev);
                      n.has(row.id) ? n.delete(row.id) : n.add(row.id);
                      return n;
                    })
                  }
                  className="w-full flex items-center gap-2.5 px-4 py-2.5 hover:bg-surface-2 transition text-left"
                >
                  {open ? <ChevronDown size={14} className="text-faint" /> : <ChevronRight size={14} className="text-faint" />}
                  <span className="text-sm text-fg flex-1 truncate">{row.question}</span>
                  <Badge tone="neutral">{row.type}</Badge>
                  <span className="text-[11px] text-faint font-mono">
                    exp: [{row.expected_pages.join(", ")}]
                  </span>
                </button>
                {open && (
                  <div
                    className="grid gap-3 px-4 py-3 border-t border-line"
                    style={{ gridTemplateColumns: `repeat(${Object.keys(row.per_method).length}, minmax(0,1fr))` }}
                  >
                    {EVAL_METHODS.filter((m) => row.per_method[m]).map((m) => (
                      <MethodColumn key={m} method={m} res={row.per_method[m]} />
                    ))}
                  </div>
                )}
              </Card>
            );
          })}
        </div>
      )}
    </Page>
  );
}

function MetricCell({ v, best }: { v: number; best: boolean }) {
  return (
    <td className="px-3 py-2.5">
      <span className={cn("tabular-nums", best ? "text-ok font-semibold" : "text-muted")}>{v.toFixed(2)}</span>
    </td>
  );
}

function MethodColumn({ method, res }: { method: string; res: EvalMethodResult }) {
  return (
    <div className="min-w-0">
      <div className="flex items-center gap-1.5 mb-1.5">
        <span className="text-[11px] font-mono font-medium text-muted truncate">{method}</span>
        <span className="text-faint text-[10px]">· {res.elapsed_ms.toFixed(0)}ms</span>
      </div>
      <div className="flex items-center gap-2 mb-1.5 text-[10px] text-faint">
        <span>hit {res.metrics.page_hit.toFixed(0)}</span>
        <span>rec {res.metrics.recall.toFixed(2)}</span>
        <span>mrr {res.metrics.mrr.toFixed(2)}</span>
        {res.verdict && (
          <Badge tone={res.verdict === "correct" ? "ok" : res.verdict === "partial" ? "warn" : "danger"}>
            {res.verdict}
          </Badge>
        )}
      </div>
      {res.error ? (
        <p className="text-[11px] text-danger">{res.error}</p>
      ) : res.items.length === 0 ? (
        <p className="text-[11px] text-faint italic">sin resultados</p>
      ) : (
        <ul className="space-y-1">
          {res.items.slice(0, 8).map((it, i) => (
            <li key={i} className="flex items-start gap-1.5 text-[11px]">
              {it.relevant ? (
                <CheckCircle2 size={11} className="text-ok flex-shrink-0 mt-0.5" />
              ) : (
                <Circle size={11} className="text-faint flex-shrink-0 mt-0.5" />
              )}
              <div className="min-w-0">
                <span className={cn(it.relevant ? "text-fg" : "text-muted")}>pág. {it.page}</span>
                {it.section_path && (
                  <span className="text-faint font-mono truncate block text-[10px]">{it.section_path}</span>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
