"use client";

import { useState } from "react";
import { search, pageImageUrl, type SearchResult, type SearchParams } from "@/lib/api";
import { Search, ChevronDown, ChevronUp, ZoomIn } from "lucide-react";
import PageLightbox from "@/components/PageLightbox";

export default function SearchPage() {
  const [query, setQuery] = useState("");
  const [submittedQuery, setSubmittedQuery] = useState("");
  const [results, setResults] = useState<SearchResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [useReranker, setUseReranker] = useState(false);
  const [useRouter, setUseRouter] = useState(false);
  const [useCtxExp, setUseCtxExp] = useState(true);
  const [topK, setTopK] = useState(3);
  const [oversample, setOversample] = useState(10);
  const [expanded, setExpanded] = useState<Set<number>>(new Set());
  const [lightbox, setLightbox] = useState<{ result: SearchResult } | null>(null);

  async function handleSearch(e: React.FormEvent) {
    e.preventDefault();
    const q = query.trim();
    if (!q) return;
    setLoading(true);
    setError(null);
    setResults([]);
    setExpanded(new Set());
    try {
      const params: SearchParams = { q, k: topK, oversample, use_reranker: useReranker, use_router: useRouter, use_context_exp: useCtxExp };
      setResults(await search(params));
      setSubmittedQuery(q);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  function toggleExpand(i: number) {
    setExpanded((prev) => { const n = new Set(prev); n.has(i) ? n.delete(i) : n.add(i); return n; });
  }

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold">Búsqueda de documentos</h1>

      <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-4">
        <form onSubmit={handleSearch} className="flex gap-2">
          <input
            className="flex-1 bg-zinc-800 border border-zinc-700 rounded-lg px-4 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
            placeholder="Escribe tu pregunta…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <button
            type="submit"
            disabled={loading}
            className="flex items-center gap-2 bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white px-4 py-2 rounded-lg text-sm font-medium transition-colors"
          >
            <Search size={15} />
            {loading ? "Buscando…" : "Buscar"}
          </button>
        </form>

        <div className="flex flex-wrap gap-4 text-sm items-center">
          <Toggle label="Argus Reranker" value={useReranker} onChange={setUseReranker} />
          <Toggle label="Self-Query Router" value={useRouter} onChange={setUseRouter} />
          <Toggle label="Context Expansion" value={useCtxExp} onChange={setUseCtxExp} />
          <Slider label="Top-K" min={1} max={20} value={topK} onChange={setTopK} />
          {useReranker && (
            <Slider label="Oversample" min={topK} max={50} value={oversample} onChange={setOversample} />
          )}
        </div>
      </div>

      {error && (
        <div className="bg-red-950 border border-red-800 text-red-300 rounded-lg p-3 text-sm">{error}</div>
      )}

      {results.length > 0 && (
        <div className="space-y-4">
          <p className="text-zinc-400 text-sm">{results.length} resultado(s)</p>
          {results.map((r, i) => (
            <div key={i} className="bg-zinc-900 border border-zinc-800 rounded-xl overflow-hidden">
              <div className="flex gap-4 p-4">
                {/* Page thumbnail — clickable */}
                <div
                  className="w-36 flex-shrink-0 bg-zinc-800 rounded-lg overflow-hidden cursor-pointer group relative"
                  onClick={() => setLightbox({ result: r })}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={pageImageUrl(r.doc_id, r.page_num)}
                    alt={`p${r.page_num}`}
                    className="w-full h-auto group-hover:opacity-80 transition-opacity"
                    loading="lazy"
                  />
                  <div className="absolute inset-0 flex items-center justify-center opacity-0 group-hover:opacity-100 transition-opacity">
                    <div className="bg-black/60 rounded-full p-2">
                      <ZoomIn size={18} className="text-white" />
                    </div>
                  </div>
                </div>

                <div className="flex-1 min-w-0 space-y-2">
                  <div className="flex items-start justify-between gap-2">
                    <span className="font-semibold text-zinc-100">#{i + 1}</span>
                    <ScoreBadge score={r.score} label={useReranker ? "Argus" : "ColQwen2"} />
                  </div>
                  <p className="text-sm text-zinc-300 truncate" title={r.filename}>{r.filename}</p>
                  <p className="text-xs text-zinc-500">Página {r.page_num}</p>
                  {Array.isArray(r.metadata.secciones) && (r.metadata.secciones as string[]).length > 0 && (
                    <p className="text-xs text-zinc-400 font-mono truncate">
                      {(r.metadata.secciones as string[]).join(" › ")}
                    </p>
                  )}
                  <div className="flex items-center gap-3">
                    <button
                      onClick={() => setLightbox({ result: r })}
                      className="flex items-center gap-1 text-xs text-blue-400 hover:text-blue-300 transition-colors"
                    >
                      <ZoomIn size={12} /> Ver heatmap
                    </button>
                    <button
                      onClick={() => toggleExpand(i)}
                      className="flex items-center gap-1 text-xs text-zinc-500 hover:text-zinc-300 transition-colors"
                    >
                      {expanded.has(i) ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                      Metadata
                    </button>
                  </div>
                  {expanded.has(i) && (
                    <pre className="text-xs bg-zinc-800 rounded p-2 overflow-auto max-h-40 whitespace-pre-wrap">
                      {JSON.stringify(r.metadata, null, 2)}
                    </pre>
                  )}
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {lightbox && (
        <PageLightbox
          docId={lightbox.result.doc_id}
          pageNum={lightbox.result.page_num}
          filename={lightbox.result.filename}
          query={submittedQuery}
          onClose={() => setLightbox(null)}
        />
      )}
    </div>
  );
}

function ScoreBadge({ score, label }: { score: number; label: string }) {
  // Mapa score → color visual (ColQwen2 típico: 10-20, Argus: 5-15)
  const pct = Math.min(score / 20, 1);
  const hue = Math.round(pct * 120); // rojo→verde
  return (
    <span
      className="text-xs px-2 py-0.5 rounded-full font-mono border"
      style={{
        borderColor: `hsl(${hue},70%,35%)`,
        backgroundColor: `hsl(${hue},70%,12%)`,
        color: `hsl(${hue},80%,65%)`,
      }}
    >
      {label} {score.toFixed(4)}
    </span>
  );
}

function Toggle({ label, value, onChange }: { label: string; value: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="flex items-center gap-2 cursor-pointer select-none">
      <div onClick={() => onChange(!value)} className={`w-9 h-5 rounded-full transition-colors ${value ? "bg-blue-600" : "bg-zinc-700"} relative`}>
        <span className={`absolute top-0.5 left-0.5 w-4 h-4 bg-white rounded-full shadow transition-transform ${value ? "translate-x-4" : ""}`} />
      </div>
      <span className="text-zinc-300">{label}</span>
    </label>
  );
}

function Slider({ label, min, max, value, onChange }: { label: string; min: number; max: number; value: number; onChange: (v: number) => void }) {
  return (
    <label className="flex items-center gap-2">
      <span className="text-zinc-400 whitespace-nowrap">{label}:</span>
      <input type="range" min={min} max={max} value={value} onChange={(e) => onChange(Number(e.target.value))} className="w-24 accent-blue-500" />
      <span className="text-zinc-300 w-4 text-center">{value}</span>
    </label>
  );
}
