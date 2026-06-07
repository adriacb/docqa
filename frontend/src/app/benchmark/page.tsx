"use client";

import { useState } from "react";
import { search, pageImageUrl, type SearchResult } from "@/lib/api";
import { Play, Loader2, ZoomIn } from "lucide-react";
import PageLightbox from "@/components/PageLightbox";

interface Config {
  label: string;
  use_reranker: boolean;
  use_router: boolean;
  use_context_exp: boolean;
}

const PRESETS: Config[] = [
  { label: "ColQwen2 baseline",      use_reranker: false, use_router: false, use_context_exp: false },
  { label: "+ Context Expansion",    use_reranker: false, use_router: false, use_context_exp: true  },
  { label: "+ Router",               use_reranker: false, use_router: true,  use_context_exp: true  },
  { label: "+ Argus",                use_reranker: true,  use_router: false, use_context_exp: true  },
  { label: "Full pipeline",          use_reranker: true,  use_router: true,  use_context_exp: true  },
];

interface RunResult {
  config: Config;
  results: SearchResult[];
  elapsed: number;
}

export default function BenchmarkPage() {
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(3);
  const [selected, setSelected] = useState<Set<number>>(new Set([0, 1]));
  const [running, setRunning] = useState(false);
  const [runResults, setRunResults] = useState<RunResult[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [lightbox, setLightbox] = useState<{ result: SearchResult; query: string } | null>(null);

  function togglePreset(i: number) {
    setSelected((prev) => {
      const next = new Set(prev);
      next.has(i) ? next.delete(i) : next.add(i);
      return next;
    });
  }

  async function handleRun() {
    if (!query.trim() || selected.size === 0) return;
    setRunning(true);
    setError(null);
    setRunResults([]);
    try {
      const results: RunResult[] = [];
      for (const i of selected) {
        const cfg = PRESETS[i];
        const t0 = performance.now();
        const res = await search({
          q: query,
          k: topK,
          oversample: 15,
          use_reranker: cfg.use_reranker,
          use_router: cfg.use_router,
          use_context_exp: cfg.use_context_exp,
        });
        results.push({ config: cfg, results: res.slice(0, topK), elapsed: (performance.now() - t0) / 1000 });
      }
      setRunResults(results);
    } catch (err) {
      setError(String(err));
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold">Benchmark de retrieval</h1>

      <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-4">
        <input
          className="w-full bg-zinc-800 border border-zinc-700 rounded-lg px-4 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
          placeholder="Query de evaluación…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />

        <div className="flex flex-wrap gap-2">
          {PRESETS.map((p, i) => (
            <button
              key={i}
              onClick={() => togglePreset(i)}
              className={`text-xs px-3 py-1.5 rounded-full border transition-colors ${
                selected.has(i)
                  ? "border-blue-500 bg-blue-900/40 text-blue-300"
                  : "border-zinc-700 text-zinc-500 hover:text-zinc-300"
              }`}
            >
              {p.label}
            </button>
          ))}
          <label className="flex items-center gap-2 text-xs text-zinc-400 ml-auto">
            Top-K:
            <input
              type="range" min={1} max={10} value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-20 accent-blue-500"
            />
            {topK}
          </label>
        </div>

        <button
          onClick={handleRun}
          disabled={running || !query.trim() || selected.size === 0}
          className="flex items-center gap-2 bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white px-4 py-2 rounded-lg text-sm font-medium transition-colors"
        >
          {running ? <Loader2 size={14} className="animate-spin" /> : <Play size={14} />}
          {running ? "Ejecutando…" : "Ejecutar benchmark"}
        </button>
      </div>

      {error && (
        <div className="bg-red-950 border border-red-800 text-red-300 rounded-lg p-3 text-sm">{error}</div>
      )}

      {runResults.length > 0 && (
        <>
          {/* Side-by-side columns */}
          <div
            className="grid gap-4"
            style={{ gridTemplateColumns: `repeat(${runResults.length}, minmax(0, 1fr))` }}
          >
            {runResults.map(({ config, results, elapsed }, ci) => (
              <div key={ci} className="space-y-3">
                <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-3">
                  <p className="font-semibold text-sm text-zinc-100">{config.label}</p>
                  <p className="text-xs text-zinc-500 mt-0.5">⏱ {elapsed.toFixed(2)}s</p>
                </div>
                {results.map((r, ri) => (
                  <div key={ri} className="bg-zinc-900 border border-zinc-800 rounded-xl overflow-hidden">
                    <div className="relative cursor-pointer group" onClick={() => setLightbox({ result: r, query })}>
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={pageImageUrl(r.doc_id, r.page_num)}
                        alt={`p${r.page_num}`}
                        className="w-full h-auto group-hover:opacity-80 transition-opacity"
                        loading="lazy"
                      />
                      <div className="absolute inset-0 flex items-center justify-center opacity-0 group-hover:opacity-100 transition-opacity">
                        <div className="bg-black/60 rounded-full p-1.5"><ZoomIn size={14} className="text-white" /></div>
                      </div>
                    </div>
                    <div className="p-2 text-xs space-y-0.5">
                      <div className="flex justify-between">
                        <span className="text-zinc-400">#{ri + 1}</span>
                        <span className="font-mono text-blue-400">{r.score.toFixed(4)}</span>
                      </div>
                      <p className="text-zinc-500 truncate">{r.filename} p.{r.page_num}</p>
                    </div>
                  </div>
                ))}
              </div>
            ))}
          </div>

          {/* Summary table */}
          <div className="overflow-x-auto">
            <table className="w-full text-sm border-collapse">
              <thead>
                <tr className="text-left text-zinc-500 border-b border-zinc-800">
                  <th className="py-2 pr-4">Config</th>
                  <th className="py-2 pr-4">Rank</th>
                  <th className="py-2 pr-4">Score</th>
                  <th className="py-2 pr-4">Fichero</th>
                  <th className="py-2 pr-4">Página</th>
                  <th className="py-2">Tiempo</th>
                </tr>
              </thead>
              <tbody>
                {runResults.flatMap(({ config, results, elapsed }) =>
                  results.map((r, ri) => (
                    <tr key={`${config.label}-${ri}`} className="border-b border-zinc-900 hover:bg-zinc-900/50">
                      <td className="py-1.5 pr-4 text-zinc-300 whitespace-nowrap">{ri === 0 ? config.label : ""}</td>
                      <td className="py-1.5 pr-4 text-zinc-500">#{ri + 1}</td>
                      <td className="py-1.5 pr-4 font-mono text-blue-400">{r.score.toFixed(4)}</td>
                      <td className="py-1.5 pr-4 text-zinc-400 max-w-xs truncate">{r.filename}</td>
                      <td className="py-1.5 pr-4 text-zinc-500">{r.page_num}</td>
                      <td className="py-1.5 text-zinc-500">{ri === 0 ? `${elapsed.toFixed(2)}s` : ""}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </>
      )}

      {lightbox && (
        <PageLightbox
          docId={lightbox.result.doc_id}
          pageNum={lightbox.result.page_num}
          filename={lightbox.result.filename}
          query={lightbox.query}
          onClose={() => setLightbox(null)}
        />
      )}
    </div>
  );
}
