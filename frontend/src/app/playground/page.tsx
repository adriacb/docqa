"use client";

import { useEffect, useState } from "react";
import {
  runEval,
  fetchGolden,
  listAuditDocuments,
  pageImageUrl,
  EVAL_METHODS,
  type EvalMethodResult,
  type EvalRetrievedItem,
  type AuditDocument,
} from "@/lib/api";
import { FlaskConical, Play, ZoomIn, CheckCircle2, Circle, Target } from "lucide-react";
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
import PageLightbox from "@/components/PageLightbox";

function parsePages(s: string): number[] {
  return s
    .split(/[,\s]+/)
    .map((x) => parseInt(x, 10))
    .filter((n) => Number.isFinite(n));
}

export default function PlaygroundPage() {
  const [query, setQuery] = useState("");
  const [docId, setDocId] = useState("");
  const [expectedStr, setExpectedStr] = useState("");
  const [methods, setMethods] = useState<Set<string>>(new Set(["hybrid+rerank", "visual+argus", "get_section"]));
  const [k, setK] = useState(5);
  const [docs, setDocs] = useState<AuditDocument[]>([]);
  const [perMethod, setPerMethod] = useState<Record<string, EvalMethodResult> | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lightbox, setLightbox] = useState<{ item: EvalRetrievedItem } | null>(null);

  useEffect(() => {
    listAuditDocuments()
      .then((d) => {
        setDocs(d);
        if (d.length && !docId) setDocId(d[0].doc_id);
      })
      .catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function toggleMethod(m: string) {
    setMethods((prev) => {
      const n = new Set(prev);
      n.has(m) ? n.delete(m) : n.add(m);
      return n;
    });
  }

  async function run() {
    const q = query.trim();
    if (!q || !docId || methods.size === 0) return;
    setRunning(true);
    setError(null);
    setPerMethod(null);
    try {
      const ordered = EVAL_METHODS.filter((m) => methods.has(m));
      const res = await runEval({
        questions: [
          { id: "q", doc_id: docId, question: q, expected_pages: parsePages(expectedStr), type: "semantic" },
        ],
        methods: ordered,
        k,
      });
      setPerMethod(res.results[0]?.per_method ?? {});
    } catch (err) {
      setError(String(err));
    } finally {
      setRunning(false);
    }
  }

  async function pickFromGolden() {
    try {
      const golden = await fetchGolden();
      if (!golden.length) return;
      const g = golden[Math.floor(Math.random() * golden.length)];
      setQuery(g.question);
      setDocId(g.doc_id);
      setExpectedStr(g.expected_pages.join(", "));
    } catch {
      /* noop */
    }
  }

  const cols = perMethod ? EVAL_METHODS.filter((m) => perMethod[m]) : [];

  return (
    <Page width="wide">
      <PageHeader
        icon={FlaskConical}
        title="Playground"
        subtitle="Inspecciona qué recupera cada método para una misma pregunta, lado a lado"
      />

      <Card className="p-4 space-y-3 mb-6">
        <div className="flex gap-2">
          <Input
            className="flex-1"
            placeholder="Pregunta a inspeccionar…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && run()}
          />
          <Button onClick={run} loading={running} disabled={!query.trim() || !docId || methods.size === 0}>
            {!running && <Play size={15} />}
            {running ? "Buscando…" : "Inspeccionar"}
          </Button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={docId}
            onChange={(e) => setDocId(e.target.value)}
            className="bg-surface-2 border border-line rounded-lg px-2.5 py-1.5 text-xs text-fg focus:outline-none focus:border-accent/50 max-w-[220px]"
          >
            {docs.length === 0 && <option value="">(sin documentos)</option>}
            {docs.map((d) => (
              <option key={d.doc_id} value={d.doc_id}>
                {d.filename}
              </option>
            ))}
          </select>
          <div className="flex items-center gap-1.5 text-xs text-muted">
            <Target size={13} className="text-faint" />
            <input
              value={expectedStr}
              onChange={(e) => setExpectedStr(e.target.value)}
              placeholder="páginas esperadas (opcional)"
              className="bg-surface-2 border border-line rounded-lg px-2.5 py-1.5 text-xs text-muted placeholder-faint focus:outline-none focus:border-accent/50 w-44"
            />
          </div>
          <Button variant="ghost" size="sm" onClick={pickFromGolden}>
            Aleatoria del golden
          </Button>
          <div className="ml-auto">
            <Slider label="Top-K" min={1} max={12} value={k} onChange={setK} />
          </div>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {EVAL_METHODS.map((m) => (
            <button
              key={m}
              onClick={() => toggleMethod(m)}
              className={cn(
                "text-[11px] px-2.5 py-1 rounded-full border transition-colors font-mono",
                methods.has(m)
                  ? "border-accent/50 bg-accent-soft text-accent-hi"
                  : "border-line text-muted hover:text-fg hover:border-line-strong"
              )}
            >
              {m}
            </button>
          ))}
        </div>
      </Card>

      {error && <ErrorBanner message={error} />}

      {!perMethod && !running && !error && (
        <EmptyState
          icon={FlaskConical}
          title="Selecciona métodos y lanza una inspección"
          hint="Verás los fragmentos/páginas que recupera cada método; los relevantes se marcan en verde si das páginas esperadas"
        />
      )}

      {perMethod && cols.length > 0 && (
        <div
          className="grid gap-4 items-start"
          style={{ gridTemplateColumns: `repeat(${cols.length}, minmax(0,1fr))` }}
        >
          {cols.map((m) => (
            <MethodColumn key={m} method={m} res={perMethod[m]} onZoom={(item) => setLightbox({ item })} />
          ))}
        </div>
      )}

      {lightbox && (
        <PageLightbox
          docId={lightbox.item.doc_id}
          pageNum={lightbox.item.page}
          filename={lightbox.item.filename}
          query={query}
          onClose={() => setLightbox(null)}
        />
      )}
    </Page>
  );
}

function MethodColumn({
  method,
  res,
  onZoom,
}: {
  method: string;
  res: EvalMethodResult;
  onZoom: (item: EvalRetrievedItem) => void;
}) {
  return (
    <div className="space-y-2 min-w-0">
      <Card className="p-3">
        <div className="flex items-center justify-between gap-2">
          <span className="font-mono text-sm text-fg truncate">{method}</span>
          <Badge tone="neutral">{res.error ? "error" : `${res.items.length}`}</Badge>
        </div>
        <div className="flex items-center gap-2.5 mt-1.5 text-[11px] text-faint">
          <span>hit {res.metrics.page_hit.toFixed(0)}</span>
          <span>rec {res.metrics.recall.toFixed(2)}</span>
          <span>mrr {res.metrics.mrr.toFixed(2)}</span>
          <span className="ml-auto">{res.elapsed_ms.toFixed(0)}ms</span>
        </div>
      </Card>

      {res.error ? (
        <Card className="p-3 text-[11px] text-danger">{res.error}</Card>
      ) : res.items.length === 0 ? (
        <Card className="p-3 text-[11px] text-faint italic">sin resultados</Card>
      ) : (
        res.items.map((it, i) => <ItemCard key={i} rank={i + 1} item={it} onZoom={onZoom} />)
      )}
    </div>
  );
}

function ItemCard({
  rank,
  item,
  onZoom,
}: {
  rank: number;
  item: EvalRetrievedItem;
  onZoom: (item: EvalRetrievedItem) => void;
}) {
  const isPage = item.kind === "page";
  return (
    <Card className={cn("overflow-hidden", item.relevant && "ring-1 ring-ok/50")}>
      <div className="flex items-center gap-1.5 px-2.5 py-1.5 border-b border-line/60">
        <span className="text-[10px] text-faint w-4">#{rank}</span>
        {item.relevant ? (
          <CheckCircle2 size={11} className="text-ok" />
        ) : (
          <Circle size={11} className="text-faint" />
        )}
        <span className="text-[11px] text-muted">pág. {item.page}</span>
        <ScorePill score={item.score} />
      </div>
      {isPage ? (
        <div className="relative cursor-pointer group" onClick={() => onZoom(item)}>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={pageImageUrl(item.doc_id, item.page)}
            alt={`p${item.page}`}
            className="w-full h-auto group-hover:opacity-80 transition-opacity"
            loading="lazy"
          />
          <div className="absolute inset-0 flex items-center justify-center opacity-0 group-hover:opacity-100 transition-opacity">
            <div className="bg-black/60 rounded-full p-1.5">
              <ZoomIn size={14} className="text-white" />
            </div>
          </div>
        </div>
      ) : (
        <div className="p-2.5 space-y-1">
          {item.section_path && (
            <p className="text-[10px] text-faint font-mono truncate" title={item.section_path}>
              {item.section_path}
            </p>
          )}
          <p className="text-[11px] text-muted leading-relaxed line-clamp-4">{item.text_snippet}</p>
        </div>
      )}
    </Card>
  );
}
