"use client";

import { useState, useCallback } from "react";
import { uploadDocuments, uploadAudit, pollJob, type Job } from "@/lib/api";
import { Upload, CheckCircle, XCircle, Loader2, Layers, Zap, ScanSearch, X } from "lucide-react";
import { Page, PageHeader, Card, Button, ErrorBanner, cn } from "@/components/ui";

type Mode = "audit" | "simple" | "structured";

export default function IngestPage() {
  const [files, setFiles] = useState<File[]>([]);
  const [dragging, setDragging] = useState(false);
  const [mode, setMode] = useState<Mode>("audit");
  const [job, setJob] = useState<Job | null>(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const addFiles = useCallback((newFiles: FileList | null) => {
    if (!newFiles) return;
    const pdfs = Array.from(newFiles).filter((f) => f.name.endsWith(".pdf"));
    setFiles((prev) => {
      const existing = new Set(prev.map((f) => f.name));
      return [...prev, ...pdfs.filter((f) => !existing.has(f.name))];
    });
  }, []);

  async function handleUpload() {
    if (!files.length) return;
    setUploading(true);
    setError(null);
    setJob(null);
    try {
      const created =
        mode === "audit" ? await uploadAudit(files) : await uploadDocuments(files, mode === "structured");
      setJob(created);
      let j = created;
      while (j.status === "queued" || j.status === "running") {
        await new Promise((r) => setTimeout(r, 1500));
        j = await pollJob(j.job_id);
        setJob({ ...j });
      }
    } catch (err) {
      setError(String(err));
    } finally {
      setUploading(false);
    }
  }

  const isDone = job?.status === "done";
  const isFailed = job?.status === "failed";

  return (
    <Page width="narrow">
      <PageHeader icon={Upload} title="Ingesta" subtitle="Sube PDFs e indéxalos para consultarlos en el chat" />

      {/* Mode selector */}
      <div className="grid grid-cols-3 gap-3 mb-5">
        <ModeCard
          active={mode === "audit"}
          onClick={() => setMode("audit")}
          icon={ScanSearch}
          title="Auditoría"
          desc="Texto + escaneados (VLM). Lo que usa el chat."
        />
        <ModeCard
          active={mode === "simple"}
          onClick={() => setMode("simple")}
          icon={Zap}
          title="Visual (ColQwen2)"
          desc="Embeddings de imagen para Playground/heatmap."
        />
        <ModeCard
          active={mode === "structured"}
          onClick={() => setMode("structured")}
          icon={Layers}
          title="Estructurada"
          desc="HiSemRAG: secciones con Claude (visual)."
        />
      </div>

      {/* Drop zone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          addFiles(e.dataTransfer.files);
        }}
        onClick={() => document.getElementById("file-input")?.click()}
        className={cn(
          "border-2 border-dashed rounded-xl p-10 text-center cursor-pointer transition-colors mb-4",
          dragging ? "border-accent bg-accent-soft" : "border-line hover:border-line-strong"
        )}
      >
        <input id="file-input" type="file" multiple accept=".pdf" className="hidden" onChange={(e) => addFiles(e.target.files)} />
        <Upload className="mx-auto mb-3 text-faint" size={30} />
        <p className="text-muted text-sm">Arrastra PDFs aquí o haz clic para seleccionar</p>
      </div>

      {/* File list */}
      {files.length > 0 && (
        <div className="space-y-2 mb-4">
          {files.map((f, i) => (
            <Card key={i} className="flex items-center justify-between px-3 py-2 text-sm">
              <span className="text-muted truncate">{f.name}</span>
              <button
                onClick={() => setFiles((prev) => prev.filter((_, j) => j !== i))}
                className="text-faint hover:text-danger ml-2 flex-shrink-0"
              >
                <X size={14} />
              </button>
            </Card>
          ))}
          <Button onClick={handleUpload} loading={uploading} className="w-full">
            {!uploading && <Upload size={15} />}
            {uploading
              ? mode === "structured"
                ? "Extrayendo estructura…"
                : "Procesando…"
              : `Ingestar ${files.length} fichero(s) · ${
                  mode === "audit" ? "Auditoría" : mode === "structured" ? "HiSemRAG" : "Visual"
                }`}
          </Button>
          {mode !== "simple" && !uploading && (
            <p className="text-xs text-faint text-center">
              {mode === "audit"
                ? "Las páginas escaneadas se transcriben con VLM (Claude) — puede tardar en documentos largos."
                : "La ingesta estructurada llama a Claude por cada página — puede tardar varios minutos."}
            </p>
          )}
        </div>
      )}

      {error && <ErrorBanner message={error} />}

      {/* Job status */}
      {job && (
        <Card
          className={cn(
            "p-4 space-y-3 mt-4",
            isDone && "border-ok/40",
            isFailed && "border-danger/40"
          )}
        >
          <div className="flex items-center gap-2 text-sm font-medium">
            {isDone && <CheckCircle size={16} className="text-ok" />}
            {isFailed && <XCircle size={16} className="text-danger" />}
            {(job.status === "queued" || job.status === "running") && (
              <Loader2 size={16} className="animate-spin text-accent" />
            )}
            <span className="capitalize text-fg">{job.status}</span>
            <span className="text-faint font-mono text-xs ml-auto">{job.job_id.slice(0, 8)}</span>
          </div>

          {/* Per-step progress */}
          {job.steps && job.steps.length > 0 && (
            <div className="space-y-1.5">
              {job.steps.map((s, i) => (
                <div key={i} className="flex items-center gap-2 text-xs">
                  {s.status === "done" ? (
                    <CheckCircle size={13} className="text-ok flex-shrink-0" />
                  ) : (
                    <Loader2 size={13} className="animate-spin text-accent flex-shrink-0" />
                  )}
                  <span className={cn("w-24 flex-shrink-0", s.status === "done" ? "text-muted" : "text-fg")}>
                    {s.name}
                  </span>
                  {s.detail && <span className="text-faint truncate flex-1">{s.detail}</span>}
                  {s.status === "done" && (
                    <span className="text-faint font-mono ml-auto flex-shrink-0">{s.elapsed_s.toFixed(1)}s</span>
                  )}
                </div>
              ))}
            </div>
          )}

          {job.result && (
            <div className="text-xs space-y-1">
              <p className="text-muted">
                {job.result.total_pages} páginas en {job.result.duration_s.toFixed(1)}s
              </p>
              {job.result.files.map((f, i) => (
                <div key={i} className={cn("flex gap-2", f.error ? "text-danger" : "text-ok")}>
                  <span>{f.error ? "✗" : "✓"}</span>
                  <span className="truncate">
                    {f.doc_id} ({f.pages_ingested} págs.)
                  </span>
                  {f.error && <span className="text-danger">{f.error}</span>}
                </div>
              ))}
            </div>
          )}

          {job.error && <p className="text-danger text-xs">{job.error}</p>}
        </Card>
      )}
    </Page>
  );
}

function ModeCard({
  active,
  onClick,
  icon: Icon,
  title,
  desc,
}: {
  active: boolean;
  onClick: () => void;
  icon: React.ComponentType<{ size?: number; className?: string }>;
  title: string;
  desc: string;
}) {
  return (
    <button
      onClick={onClick}
      className={cn(
        "flex items-start gap-3 p-4 rounded-xl border text-left transition-colors",
        active ? "border-accent/50 bg-accent-soft" : "border-line hover:border-line-strong"
      )}
    >
      <Icon size={20} className={cn("mt-0.5", active ? "text-accent-hi" : "text-faint")} />
      <div>
        <p className={cn("font-medium text-sm", active ? "text-fg" : "text-muted")}>{title}</p>
        <p className="text-xs text-faint mt-0.5">{desc}</p>
      </div>
    </button>
  );
}
