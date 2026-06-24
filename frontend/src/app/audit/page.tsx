"use client";

import { useCallback, useEffect, useState } from "react";
import {
  answerAudit,
  searchAudit,
  listAuditDocuments,
  deleteAuditDocument,
  ingestAudit,
  pollJob,
  type AuditDocument,
  type ChunkResult,
} from "@/lib/api";
import { ScanSearch, Send, Search, FileText, Trash2, Plus, X } from "lucide-react";
import {
  Page,
  PageHeader,
  Card,
  Button,
  Input,
  Slider,
  Badge,
  ScorePill,
  EmptyState,
  ErrorBanner,
  cn,
} from "@/components/ui";

type Mode = "answer" | "search";

export default function AuditPage() {
  const [docs, setDocs] = useState<AuditDocument[]>([]);
  const [docFilter, setDocFilter] = useState<string>("");
  const [query, setQuery] = useState("");
  const [k, setK] = useState(8);
  const [mode, setMode] = useState<Mode>("answer");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [answer, setAnswer] = useState<string | null>(null);
  const [sources, setSources] = useState<ChunkResult[]>([]);
  const [timings, setTimings] = useState<Record<string, number>>({});

  const refreshDocs = useCallback(async () => {
    try {
      setDocs(await listAuditDocuments());
    } catch (err) {
      setError(String(err));
    }
  }, []);

  useEffect(() => {
    refreshDocs();
  }, [refreshDocs]);

  async function run() {
    const q = query.trim();
    if (!q) return;
    setRunning(true);
    setError(null);
    setAnswer(null);
    setSources([]);
    setTimings({});
    try {
      const doc_id = docFilter || null;
      if (mode === "answer") {
        const res = await answerAudit({ query: q, k, doc_id });
        setAnswer(res.answer);
        setSources(res.sources);
        setTimings(res.timings);
      } else {
        const res = await searchAudit({ query: q, k, doc_id });
        setSources(res.results);
        setTimings(res.timings);
      }
    } catch (err) {
      setError(String(err));
    } finally {
      setRunning(false);
    }
  }

  const totalMs = timings.total_ms ?? 0;
  const answerMs = timings.answer_ms ?? 0;

  return (
    <Page width="wide">
      <PageHeader
        icon={ScanSearch}
        title="Auditoría"
        subtitle="Recuperación híbrida (denso + BM25) sobre chunks con cita de página"
      />

      {error && <ErrorBanner message={error} />}

      <div className="grid grid-cols-[1fr_280px] gap-5 items-start">
        {/* Main column */}
        <div className="space-y-5 min-w-0">
          <Card className="p-4 space-y-3">
            <div className="flex gap-2">
              <Input
                className="flex-1"
                placeholder="Pregunta de auditoría…"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && run()}
              />
              <Button onClick={run} loading={running} disabled={!query.trim()}>
                {!running && (mode === "answer" ? <Send size={15} /> : <Search size={15} />)}
                {running ? "Ejecutando…" : mode === "answer" ? "Responder" : "Buscar"}
              </Button>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <div className="flex rounded-lg border border-line overflow-hidden text-xs">
                {(["answer", "search"] as Mode[]).map((m) => (
                  <button
                    key={m}
                    onClick={() => setMode(m)}
                    className={cn(
                      "px-3 py-1.5 transition-colors",
                      mode === m ? "bg-accent-soft text-accent-hi font-medium" : "text-muted hover:text-fg"
                    )}
                  >
                    {m === "answer" ? "Respuesta citada" : "Solo recuperación"}
                  </button>
                ))}
              </div>
              {docFilter && (
                <Badge tone="accent">
                  {docFilter}
                  <button onClick={() => setDocFilter("")} className="ml-1 hover:text-fg">
                    <X size={10} />
                  </button>
                </Badge>
              )}
              <div className="ml-auto">
                <Slider label="Top-K" min={1} max={20} value={k} onChange={setK} />
              </div>
            </div>
          </Card>

          {/* Answer */}
          {answer && (
            <Card className="p-5 space-y-3">
              <div className="flex items-center gap-2">
                <Badge tone="ok">Respuesta</Badge>
                {answerMs > 0 && (
                  <span className="text-[11px] text-faint tabular-nums">
                    LLM {(answerMs / 1000).toFixed(1)}s
                  </span>
                )}
              </div>
              <p className="text-sm text-fg leading-relaxed whitespace-pre-wrap">{answer}</p>
            </Card>
          )}

          {/* Sources / results */}
          {sources.length > 0 && (
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <p className="text-xs font-medium uppercase tracking-wider text-faint">
                  {mode === "answer" ? "Fuentes citadas" : "Fragmentos recuperados"} · {sources.length}
                </p>
                {totalMs > 0 && (
                  <span className="text-[11px] text-faint tabular-nums">
                    retrieval {totalMs.toFixed(0)}ms
                  </span>
                )}
              </div>
              {sources.map((r) => (
                <Card key={r.chunk_id} className="p-3 space-y-1.5">
                  <div className="flex items-center gap-2">
                    <FileText size={13} className="text-faint flex-shrink-0" />
                    <span className="text-xs text-fg truncate" title={r.filename}>
                      {r.doc_id}
                    </span>
                    <Badge tone="neutral" className="flex-shrink-0">
                      {r.page_first === r.page_last
                        ? `pág. ${r.page_first}`
                        : `págs. ${r.page_first}-${r.page_last}`}
                    </Badge>
                    {r.element_types.map((t) => (
                      <Badge key={t} tone="neutral" className="flex-shrink-0">
                        {t}
                      </Badge>
                    ))}
                    <span className="ml-auto flex-shrink-0">
                      <ScorePill score={r.score} />
                    </span>
                  </div>
                  {r.section_path && (
                    <p className="text-[10px] text-faint font-mono truncate">{r.section_path}</p>
                  )}
                  <p className="text-xs text-muted leading-relaxed line-clamp-4">{r.text_snippet}</p>
                </Card>
              ))}
            </div>
          )}

          {!answer && sources.length === 0 && !running && (
            <EmptyState
              icon={ScanSearch}
              title="Haz una pregunta de auditoría"
              hint="Recuperación híbrida denso + BM25; cada fragmento conserva su página de origen"
            />
          )}
        </div>

        {/* Side column: corpus */}
        <DocPanel
          docs={docs}
          active={docFilter}
          onSelect={(id) => setDocFilter((cur) => (cur === id ? "" : id))}
          onRefresh={refreshDocs}
        />
      </div>
    </Page>
  );
}

function DocPanel({
  docs,
  active,
  onSelect,
  onRefresh,
}: {
  docs: AuditDocument[];
  active: string;
  onSelect: (docId: string) => void;
  onRefresh: () => void;
}) {
  const [path, setPath] = useState("");
  const [ingesting, setIngesting] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  async function ingest() {
    const p = path.trim();
    if (!p) return;
    setIngesting(true);
    setErr(null);
    try {
      let job = await ingestAudit([p]);
      while (job.status === "queued" || job.status === "running") {
        await new Promise((r) => setTimeout(r, 1500));
        job = await pollJob(job.job_id);
      }
      if (job.status === "failed") setErr(job.error ?? "Ingesta fallida");
      setPath("");
      onRefresh();
    } catch (e) {
      setErr(String(e));
    } finally {
      setIngesting(false);
    }
  }

  async function remove(docId: string) {
    if (!confirm(`¿Eliminar chunks de "${docId}"?`)) return;
    try {
      await deleteAuditDocument(docId);
      onRefresh();
    } catch (e) {
      setErr(String(e));
    }
  }

  return (
    <Card className="p-3 space-y-3 sticky top-4">
      <p className="text-xs font-medium uppercase tracking-wider text-faint">Corpus de chunks</p>

      <div className="space-y-1.5">
        <Input
          placeholder="Ruta PDF en el servidor…"
          value={path}
          onChange={(e) => setPath(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && ingest()}
          className="text-xs"
        />
        <Button onClick={ingest} loading={ingesting} disabled={!path.trim()} className="w-full" size="sm">
          {!ingesting && <Plus size={14} />}
          {ingesting ? "Ingestando…" : "Ingestar"}
        </Button>
        {err && <p className="text-[11px] text-danger">{err}</p>}
      </div>

      <div className="border-t border-line pt-2 space-y-1">
        {docs.length === 0 ? (
          <p className="text-[11px] text-faint py-2 text-center">Sin documentos indexados</p>
        ) : (
          docs.map((d) => (
            <div
              key={d.doc_id}
              className={cn(
                "group flex items-center gap-1.5 rounded-lg px-2 py-1.5 cursor-pointer transition-colors",
                active === d.doc_id ? "bg-accent-soft" : "hover:bg-surface-2"
              )}
              onClick={() => onSelect(d.doc_id)}
            >
              <FileText size={12} className="text-faint flex-shrink-0" />
              <div className="min-w-0 flex-1">
                <p className={cn("text-xs truncate", active === d.doc_id ? "text-accent-hi" : "text-fg")}>
                  {d.doc_id}
                </p>
                <p className="text-[10px] text-faint">
                  {d.chunk_count} chunks · {d.page_count} págs
                </p>
              </div>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  remove(d.doc_id);
                }}
                className="text-faint hover:text-danger opacity-0 group-hover:opacity-100 transition-opacity flex-shrink-0"
              >
                <Trash2 size={13} />
              </button>
            </div>
          ))
        )}
      </div>
    </Card>
  );
}
