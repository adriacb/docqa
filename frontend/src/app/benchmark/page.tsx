"use client";

import { useMemo, useState } from "react";
import {
  runExperiment,
  PRESET_CONFIGS,
  type ExperimentConfig,
  type ExperimentRunResult,
  type SearchResult,
} from "@/lib/api";
import {
  useDatasets,
  useBenchmarkRuns,
  type SavedBenchmarkRun,
} from "@/lib/storage";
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
} from "lucide-react";
import {
  Page,
  PageHeader,
  Card,
  Button,
  Slider,
  Badge,
  ScorePill,
  ErrorBanner,
  EmptyState,
  cn,
} from "@/components/ui";

interface QueryRow {
  query: string;
  runs: ExperimentRunResult[];
}

function pageKey(r: SearchResult) {
  return `${r.doc_id}::${r.page_num}`;
}

function jaccard(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 && b.size === 0) return 1;
  let inter = 0;
  for (const x of a) if (b.has(x)) inter++;
  const union = a.size + b.size - inter;
  return union === 0 ? 0 : inter / union;
}

interface ConfigMetrics {
  label: string;
  avgLatency: number;
  avgTopScore: number;
  avgScore: number;
  agreement: number; // mean Jaccard vs baseline (config 0)
  errors: number;
}

function computeMetrics(rows: QueryRow[], configs: ExperimentConfig[]): ConfigMetrics[] {
  return configs.map((cfg, ci) => {
    let latency = 0;
    let topScore = 0;
    let scoreSum = 0;
    let scoreCount = 0;
    let agreement = 0;
    let errors = 0;
    let n = 0;

    for (const row of rows) {
      const run = row.runs[ci];
      if (!run) continue;
      n++;
      if (run.error) errors++;
      latency += run.elapsed_ms;
      if (run.results.length) {
        topScore += run.results[0].score;
        for (const r of run.results) {
          scoreSum += r.score;
          scoreCount++;
        }
      }
      // agreement vs baseline
      const base = row.runs[0];
      if (base) {
        const setA = new Set(run.results.map(pageKey));
        const setB = new Set(base.results.map(pageKey));
        agreement += jaccard(setA, setB);
      }
    }

    return {
      label: cfg.label,
      avgLatency: n ? latency / n : 0,
      avgTopScore: n ? topScore / n : 0,
      avgScore: scoreCount ? scoreSum / scoreCount : 0,
      agreement: n ? agreement / n : 0,
      errors,
    };
  });
}

export default function BenchmarkPage() {
  const { datasets, create, remove: removeDataset } = useDatasets();
  const { runs: savedRuns, save: saveRun, remove: removeRun } = useBenchmarkRuns();

  const [queriesText, setQueriesText] = useState("");
  const [k, setK] = useState(4);
  const [selected, setSelected] = useState<Set<number>>(new Set([0, 3]));
  const [rows, setRows] = useState<QueryRow[]>([]);
  const [activeConfigs, setActiveConfigs] = useState<ExperimentConfig[]>([]);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<Set<number>>(new Set());
  const [showHistory, setShowHistory] = useState(false);

  const queries = useMemo(
    () => queriesText.split("\n").map((q) => q.trim()).filter(Boolean),
    [queriesText]
  );

  function toggleConfig(i: number) {
    setSelected((prev) => {
      const n = new Set(prev);
      n.has(i) ? n.delete(i) : n.add(i);
      return n;
    });
  }

  function toggleRow(i: number) {
    setExpanded((prev) => {
      const n = new Set(prev);
      n.has(i) ? n.delete(i) : n.add(i);
      return n;
    });
  }

  async function runBenchmark() {
    if (!queries.length || selected.size === 0) return;
    const configs = [...selected].sort().map((i) => PRESET_CONFIGS[i]);
    setRunning(true);
    setError(null);
    setRows([]);
    setActiveConfigs(configs);
    setProgress({ done: 0, total: queries.length });
    const collected: QueryRow[] = [];
    try {
      for (let i = 0; i < queries.length; i++) {
        const res = await runExperiment({
          query: queries[i],
          configs,
          k,
          oversample: Math.max(k * 4, 15),
        });
        collected.push({ query: queries[i], runs: res.runs });
        setRows([...collected]);
        setProgress({ done: i + 1, total: queries.length });
      }
    } catch (err) {
      setError(String(err));
    } finally {
      setRunning(false);
      setProgress(null);
    }
  }

  function handleSaveDataset() {
    const name = prompt("Nombre del dataset:");
    if (name) create(name, queries);
  }

  function handleSaveRun() {
    if (!rows.length) return;
    const name = prompt("Nombre del run:", `Run ${new Date().toLocaleString()}`);
    if (!name) return;
    saveRun({
      name,
      k,
      configs: activeConfigs,
      queries: rows.map((r) => r.query),
      matrix: rows,
    });
  }

  function loadSavedRun(run: SavedBenchmarkRun) {
    setRows(run.matrix);
    setActiveConfigs(run.configs);
    setQueriesText(run.queries.join("\n"));
    setK(run.k);
    setShowHistory(false);
  }

  const metrics = useMemo(
    () => (rows.length ? computeMetrics(rows, activeConfigs) : []),
    [rows, activeConfigs]
  );

  const bestLatency = Math.min(...metrics.map((m) => m.avgLatency || Infinity));
  const bestTop = Math.max(...metrics.map((m) => m.avgTopScore));

  return (
    <Page width="wide">
      <PageHeader
        icon={BarChart3}
        title="Benchmark"
        subtitle="Ejecuta datasets de queries contra varias configuraciones y compara métricas"
        actions={
          <>
            <Button variant="outline" size="sm" onClick={() => setShowHistory((v) => !v)}>
              <History size={14} /> Historial ({savedRuns.length})
            </Button>
            <Button variant="outline" size="sm" onClick={handleSaveRun} disabled={!rows.length}>
              <Save size={14} /> Guardar run
            </Button>
          </>
        }
      />

      {/* History dropdown */}
      {showHistory && (
        <Card className="p-3 mb-4">
          {savedRuns.length === 0 ? (
            <p className="text-sm text-faint">No hay runs guardados todavía.</p>
          ) : (
            <div className="space-y-1.5">
              {savedRuns.map((run) => (
                <div
                  key={run.id}
                  className="flex items-center gap-3 rounded-lg px-3 py-2 hover:bg-surface-2 group"
                >
                  <History size={14} className="text-faint" />
                  <button onClick={() => loadSavedRun(run)} className="flex-1 text-left min-w-0">
                    <p className="text-sm text-fg truncate">{run.name}</p>
                    <p className="text-[11px] text-faint">
                      {run.queries.length} queries · {run.configs.length} configs ·{" "}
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

      <div className="grid grid-cols-1 lg:grid-cols-[1fr_280px] gap-4 mb-6 items-start">
        {/* Query editor */}
        <Card className="p-4 space-y-3">
          <div className="flex items-center justify-between">
            <label className="text-sm font-medium text-fg">Queries de evaluación</label>
            <span className="text-[11px] text-faint">{queries.length} queries</span>
          </div>
          <textarea
            value={queriesText}
            onChange={(e) => setQueriesText(e.target.value)}
            placeholder={"Una query por línea…\n¿Qué requisitos se mencionan?\nResume el capítulo 3"}
            rows={6}
            className="w-full bg-surface-2 border border-line rounded-lg px-3 py-2 text-sm text-fg placeholder-faint focus:outline-none focus:border-accent/60 resize-y font-mono"
          />
          <div className="flex flex-wrap items-center gap-2">
            <Button variant="outline" size="sm" onClick={handleSaveDataset} disabled={!queries.length}>
              <Plus size={13} /> Guardar dataset
            </Button>
            <Slider label="Top-K" min={1} max={10} value={k} onChange={setK} />
          </div>
        </Card>

        {/* Datasets + configs */}
        <div className="space-y-4">
          <Card className="p-4 space-y-2">
            <div className="flex items-center gap-1.5 text-sm font-medium text-fg mb-1">
              <Database size={14} className="text-faint" /> Datasets
            </div>
            {datasets.length === 0 ? (
              <p className="text-[11px] text-faint">Guarda tus queries como dataset reutilizable.</p>
            ) : (
              <div className="space-y-1">
                {datasets.map((ds) => (
                  <div key={ds.id} className="flex items-center gap-2 group">
                    <button
                      onClick={() => setQueriesText(ds.queries.join("\n"))}
                      className="flex-1 text-left text-xs text-muted hover:text-fg truncate"
                    >
                      {ds.name}{" "}
                      <span className="text-faint">({ds.queries.length})</span>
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

          <Card className="p-4 space-y-2">
            <p className="text-sm font-medium text-fg mb-1">Configuraciones</p>
            <div className="flex flex-wrap gap-1.5">
              {PRESET_CONFIGS.map((p, i) => (
                <button
                  key={i}
                  onClick={() => toggleConfig(i)}
                  className={cn(
                    "text-[11px] px-2.5 py-1 rounded-full border transition-colors",
                    selected.has(i)
                      ? "border-accent/50 bg-accent-soft text-accent-hi"
                      : "border-line text-muted hover:text-fg"
                  )}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </Card>

          <Button
            onClick={runBenchmark}
            loading={running}
            disabled={!queries.length || selected.size === 0}
            className="w-full"
          >
            {!running && <Play size={15} />}
            {running && progress
              ? `Ejecutando ${progress.done}/${progress.total}…`
              : `Ejecutar (${queries.length}×${selected.size})`}
          </Button>
        </div>
      </div>

      {error && <ErrorBanner message={error} />}

      {rows.length === 0 && !running && !error && (
        <EmptyState
          icon={BarChart3}
          title="Sin resultados todavía"
          hint="Define queries, elige configuraciones y ejecuta el benchmark"
        />
      )}

      {/* Metrics summary */}
      {metrics.length > 0 && (
        <Card className="overflow-hidden mb-6">
          <div className="px-4 py-2.5 border-b border-line">
            <p className="text-sm font-medium text-fg">Métricas agregadas</p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-faint border-b border-line text-xs">
                  <th className="px-4 py-2 font-medium">Configuración</th>
                  <th className="px-4 py-2 font-medium">Latencia media</th>
                  <th className="px-4 py-2 font-medium">Top-1 score</th>
                  <th className="px-4 py-2 font-medium">Score medio</th>
                  <th className="px-4 py-2 font-medium" title="Mean Jaccard de páginas vs baseline">
                    Acuerdo c/ baseline
                  </th>
                  <th className="px-4 py-2 font-medium">Errores</th>
                </tr>
              </thead>
              <tbody>
                {metrics.map((m) => (
                  <tr key={m.label} className="border-b border-line/50 last:border-0 hover:bg-surface-2">
                    <td className="px-4 py-2.5 text-fg">{m.label}</td>
                    <td className="px-4 py-2.5">
                      <span
                        className={cn(
                          "tabular-nums",
                          m.avgLatency === bestLatency ? "text-ok font-medium" : "text-muted"
                        )}
                      >
                        {m.avgLatency.toFixed(0)} ms
                      </span>
                    </td>
                    <td className="px-4 py-2.5">
                      <span
                        className={cn(
                          "tabular-nums",
                          m.avgTopScore === bestTop ? "text-ok font-medium" : "text-muted"
                        )}
                      >
                        {m.avgTopScore.toFixed(3)}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 text-muted tabular-nums">{m.avgScore.toFixed(3)}</td>
                    <td className="px-4 py-2.5">
                      <div className="flex items-center gap-2">
                        <div className="w-16 h-1.5 rounded-full bg-surface-3 overflow-hidden">
                          <div
                            className="h-full bg-accent rounded-full"
                            style={{ width: `${m.agreement * 100}%` }}
                          />
                        </div>
                        <span className="text-faint text-xs tabular-nums">
                          {(m.agreement * 100).toFixed(0)}%
                        </span>
                      </div>
                    </td>
                    <td className="px-4 py-2.5">
                      {m.errors > 0 ? (
                        <Badge tone="danger">{m.errors}</Badge>
                      ) : (
                        <span className="text-faint">—</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {/* Per-query drilldown */}
      {rows.length > 0 && (
        <div className="space-y-2">
          <p className="text-sm font-medium text-fg">Detalle por query</p>
          {rows.map((row, i) => (
            <Card key={i} className="overflow-hidden">
              <button
                onClick={() => toggleRow(i)}
                className="w-full flex items-center gap-2.5 px-4 py-2.5 hover:bg-surface-2 transition text-left"
              >
                {expanded.has(i) ? (
                  <ChevronDown size={14} className="text-faint" />
                ) : (
                  <ChevronRight size={14} className="text-faint" />
                )}
                <span className="text-sm text-fg flex-1 truncate">{row.query}</span>
                <span className="text-[11px] text-faint">{row.runs.length} configs</span>
              </button>
              {expanded.has(i) && (
                <div
                  className="grid gap-3 px-4 py-3 border-t border-line"
                  style={{ gridTemplateColumns: `repeat(${row.runs.length}, minmax(0,1fr))` }}
                >
                  {row.runs.map((run) => (
                    <div key={run.label} className="min-w-0">
                      <p className="text-[11px] font-medium text-muted mb-1.5 truncate">
                        {run.label}{" "}
                        <span className="text-faint">· {run.elapsed_ms.toFixed(0)}ms</span>
                      </p>
                      {run.error ? (
                        <p className="text-[11px] text-danger">{run.error}</p>
                      ) : (
                        <ul className="space-y-1">
                          {run.results.map((r, ri) => (
                            <li
                              key={`${pageKey(r)}-${ri}`}
                              className="flex items-center gap-1.5 text-[11px]"
                            >
                              <span className="text-faint w-3">{ri + 1}</span>
                              <span className="text-muted truncate flex-1" title={r.filename}>
                                {r.filename} p.{r.page_num}
                              </span>
                              <ScorePill score={r.score} />
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </Card>
          ))}
        </div>
      )}
    </Page>
  );
}
