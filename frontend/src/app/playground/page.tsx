"use client";

import { useMemo, useState } from "react";
import {
  runExperiment,
  pageImageUrl,
  PRESET_CONFIGS,
  type ExperimentConfig,
  type ExperimentRunResult,
  type SearchResult,
} from "@/lib/api";
import { FlaskConical, Play, ZoomIn, Link2, AlertTriangle } from "lucide-react";
import {
  Page,
  PageHeader,
  Card,
  Button,
  Input,
  Slider,
  Badge,
  ScorePill,
  ErrorBanner,
  EmptyState,
  cn,
} from "@/components/ui";
import { TimingBar } from "@/components/TimingBar";
import PageLightbox from "@/components/PageLightbox";

function pageKey(r: SearchResult) {
  return `${r.doc_id}::${r.page_num}`;
}

export default function PlaygroundPage() {
  const [query, setQuery] = useState("");
  const [submitted, setSubmitted] = useState("");
  const [k, setK] = useState(4);
  const [selected, setSelected] = useState<Set<number>>(new Set([0, 1]));
  const [runs, setRuns] = useState<ExperimentRunResult[]>([]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lightbox, setLightbox] = useState<{ r: SearchResult } | null>(null);

  function toggle(i: number) {
    setSelected((prev) => {
      const n = new Set(prev);
      n.has(i) ? n.delete(i) : n.add(i);
      return n;
    });
  }

  async function run() {
    const q = query.trim();
    if (!q || selected.size === 0) return;
    setRunning(true);
    setError(null);
    setRuns([]);
    try {
      const configs: ExperimentConfig[] = [...selected].sort().map((i) => PRESET_CONFIGS[i]);
      const res = await runExperiment({ query: q, configs, k, oversample: Math.max(k * 4, 15) });
      setRuns(res.runs);
      setSubmitted(q);
    } catch (err) {
      setError(String(err));
    } finally {
      setRunning(false);
    }
  }

  // page → number of configs that surfaced it (for "shared" highlighting)
  const sharedCount = useMemo(() => {
    const m = new Map<string, number>();
    for (const run of runs) {
      const seen = new Set<string>();
      for (const r of run.results) {
        const key = pageKey(r);
        if (seen.has(key)) continue;
        seen.add(key);
        m.set(key, (m.get(key) ?? 0) + 1);
      }
    }
    return m;
  }, [runs]);

  return (
    <Page width="wide">
      <PageHeader
        icon={FlaskConical}
        title="Playground A/B"
        subtitle="Compara configuraciones del pipeline lado a lado sobre una misma query"
      />

      <Card className="p-4 space-y-4 mb-6">
        <div className="flex gap-2">
          <Input
            className="flex-1"
            placeholder="Query de evaluación…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && run()}
          />
          <Button onClick={run} loading={running} disabled={!query.trim() || selected.size === 0}>
            {!running && <Play size={15} />}
            {running ? "Ejecutando…" : "Comparar"}
          </Button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {PRESET_CONFIGS.map((p, i) => (
            <button
              key={i}
              onClick={() => toggle(i)}
              className={cn(
                "text-xs px-3 py-1.5 rounded-full border transition-colors",
                selected.has(i)
                  ? "border-accent/50 bg-accent-soft text-accent-hi"
                  : "border-line text-muted hover:text-fg hover:border-line-strong"
              )}
            >
              {p.label}
            </button>
          ))}
          <div className="ml-auto">
            <Slider label="Top-K" min={1} max={10} value={k} onChange={setK} />
          </div>
        </div>
      </Card>

      {error && <ErrorBanner message={error} />}

      {runs.length === 0 && !running && !error && (
        <EmptyState
          icon={FlaskConical}
          title="Selecciona configuraciones y lanza una comparación"
          hint="Las páginas que aparecen en varias configs se resaltan para comparar overlap"
        />
      )}

      {runs.length > 0 && (
        <div
          className="grid gap-4 items-start"
          style={{ gridTemplateColumns: `repeat(${runs.length}, minmax(0,1fr))` }}
        >
          {runs.map((run) => (
            <div key={run.label} className="space-y-3 min-w-0">
              {/* Column header */}
              <Card className="p-3">
                <div className="flex items-center justify-between gap-2 mb-2">
                  <p className="font-medium text-sm text-fg truncate">{run.label}</p>
                  {run.error ? (
                    <Badge tone="danger">
                      <AlertTriangle size={10} /> error
                    </Badge>
                  ) : (
                    <Badge tone="neutral">{run.results.length}</Badge>
                  )}
                </div>
                {run.error ? (
                  <p className="text-[11px] text-danger truncate" title={run.error}>
                    {run.error}
                  </p>
                ) : (
                  <TimingBar timings={run.timings} total={run.elapsed_ms} />
                )}
              </Card>

              {/* Results */}
              {run.results.map((r, ri) => {
                const shared = (sharedCount.get(pageKey(r)) ?? 0) > 1;
                return (
                  <Card
                    key={`${pageKey(r)}-${ri}`}
                    className={cn("overflow-hidden", shared && "ring-1 ring-accent/40")}
                  >
                    <div
                      className="relative cursor-pointer group"
                      onClick={() => setLightbox({ r })}
                    >
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={pageImageUrl(r.doc_id, r.page_num)}
                        alt={`p${r.page_num}`}
                        className="w-full h-auto group-hover:opacity-80 transition-opacity"
                        loading="lazy"
                      />
                      <div className="absolute top-1.5 left-1.5 flex gap-1">
                        <Badge tone="neutral" className="bg-black/60 backdrop-blur">
                          #{ri + 1}
                        </Badge>
                        {shared && (
                          <Badge tone="accent" className="bg-black/60 backdrop-blur">
                            <Link2 size={9} /> shared
                          </Badge>
                        )}
                      </div>
                      <div className="absolute inset-0 flex items-center justify-center opacity-0 group-hover:opacity-100 transition-opacity">
                        <div className="bg-black/60 rounded-full p-1.5">
                          <ZoomIn size={14} className="text-white" />
                        </div>
                      </div>
                    </div>
                    <div className="p-2 space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[11px] text-muted truncate" title={r.filename}>
                          {r.filename}
                        </span>
                        <ScorePill score={r.score} />
                      </div>
                      <p className="text-[10px] text-faint">pág. {r.page_num}</p>
                      {Array.isArray(r.metadata?.secciones) &&
                        (r.metadata.secciones as string[]).length > 0 && (
                          <p className="text-[10px] text-faint font-mono truncate">
                            {(r.metadata.secciones as string[]).join(" › ")}
                          </p>
                        )}
                    </div>
                  </Card>
                );
              })}
            </div>
          ))}
        </div>
      )}

      {lightbox && (
        <PageLightbox
          docId={lightbox.r.doc_id}
          pageNum={lightbox.r.page_num}
          filename={lightbox.r.filename}
          query={submitted}
          onClose={() => setLightbox(null)}
        />
      )}
    </Page>
  );
}
