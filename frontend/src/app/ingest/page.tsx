"use client";

import { useState, useCallback } from "react";
import { uploadDocuments, pollJob, type Job } from "@/lib/api";
import { Upload, CheckCircle, XCircle, Loader2, Layers, Zap } from "lucide-react";

export default function IngestPage() {
  const [files, setFiles] = useState<File[]>([]);
  const [dragging, setDragging] = useState(false);
  const [structured, setStructured] = useState(false);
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
      const created = await uploadDocuments(files, structured);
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
    <div className="max-w-2xl space-y-6">
      <h1 className="text-2xl font-bold">Ingesta de documentos</h1>

      {/* Mode selector */}
      <div className="grid grid-cols-2 gap-3">
        <button
          onClick={() => setStructured(false)}
          className={`flex items-start gap-3 p-4 rounded-xl border text-left transition-colors ${
            !structured
              ? "border-blue-500 bg-blue-900/20 text-white"
              : "border-zinc-700 text-zinc-400 hover:border-zinc-500"
          }`}
        >
          <Zap size={20} className={!structured ? "text-blue-400 mt-0.5" : "mt-0.5"} />
          <div>
            <p className="font-medium text-sm">Simple</p>
            <p className="text-xs text-zinc-500 mt-0.5">Solo embeddings ColQwen2. Rápido.</p>
          </div>
        </button>
        <button
          onClick={() => setStructured(true)}
          className={`flex items-start gap-3 p-4 rounded-xl border text-left transition-colors ${
            structured
              ? "border-blue-500 bg-blue-900/20 text-white"
              : "border-zinc-700 text-zinc-400 hover:border-zinc-500"
          }`}
        >
          <Layers size={20} className={structured ? "text-blue-400 mt-0.5" : "mt-0.5"} />
          <div>
            <p className="font-medium text-sm">Estructurada (HiSemRAG)</p>
            <p className="text-xs text-zinc-500 mt-0.5">Extrae secciones con Claude + Context Expansion.</p>
          </div>
        </button>
      </div>

      {/* Drop zone */}
      <div
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); addFiles(e.dataTransfer.files); }}
        onClick={() => document.getElementById("file-input")?.click()}
        className={`border-2 border-dashed rounded-xl p-10 text-center cursor-pointer transition-colors ${
          dragging ? "border-blue-500 bg-blue-950/20" : "border-zinc-700 hover:border-zinc-500"
        }`}
      >
        <input
          id="file-input"
          type="file"
          multiple
          accept=".pdf"
          className="hidden"
          onChange={(e) => addFiles(e.target.files)}
        />
        <Upload className="mx-auto mb-3 text-zinc-500" size={32} />
        <p className="text-zinc-400 text-sm">Arrastra PDFs aquí o haz clic para seleccionar</p>
      </div>

      {/* File list */}
      {files.length > 0 && (
        <div className="space-y-2">
          {files.map((f, i) => (
            <div key={i} className="flex items-center justify-between bg-zinc-900 border border-zinc-800 rounded-lg px-3 py-2 text-sm">
              <span className="text-zinc-300 truncate">{f.name}</span>
              <button
                onClick={() => setFiles((prev) => prev.filter((_, j) => j !== i))}
                className="text-zinc-600 hover:text-red-400 ml-2 flex-shrink-0"
              >
                ×
              </button>
            </div>
          ))}
          <button
            onClick={handleUpload}
            disabled={uploading}
            className="w-full flex items-center justify-center gap-2 bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white py-2 rounded-lg text-sm font-medium transition-colors mt-2"
          >
            {uploading ? <Loader2 size={15} className="animate-spin" /> : <Upload size={15} />}
            {uploading
              ? structured ? "Extrayendo estructura…" : "Procesando…"
              : `Ingestar ${files.length} fichero(s) · ${structured ? "HiSemRAG" : "Simple"}`}
          </button>
          {structured && !uploading && (
            <p className="text-xs text-zinc-500 text-center">
              La ingesta estructurada llama a Claude por cada página — puede tardar varios minutos.
            </p>
          )}
        </div>
      )}

      {error && (
        <div className="bg-red-950 border border-red-800 text-red-300 rounded-lg p-3 text-sm">{error}</div>
      )}

      {/* Job status */}
      {job && (
        <div className={`border rounded-xl p-4 space-y-3 ${
          isDone ? "border-green-800 bg-green-950/20" :
          isFailed ? "border-red-800 bg-red-950/20" :
          "border-zinc-700 bg-zinc-900"
        }`}>
          <div className="flex items-center gap-2 text-sm font-medium">
            {isDone && <CheckCircle size={16} className="text-green-400" />}
            {isFailed && <XCircle size={16} className="text-red-400" />}
            {(job.status === "queued" || job.status === "running") && (
              <Loader2 size={16} className="animate-spin text-blue-400" />
            )}
            <span className="capitalize">{job.status}</span>
            <span className="text-zinc-500 font-mono text-xs ml-auto">{job.job_id.slice(0, 8)}</span>
          </div>

          {job.result && (
            <div className="text-xs space-y-1">
              <p className="text-zinc-400">
                {job.result.total_pages} páginas en {job.result.duration_s.toFixed(1)}s
              </p>
              {job.result.files.map((f, i) => (
                <div key={i} className={`flex gap-2 ${f.error ? "text-red-400" : "text-green-400"}`}>
                  <span>{f.error ? "✗" : "✓"}</span>
                  <span className="truncate">{f.doc_id} ({f.pages_ingested} págs.)</span>
                  {f.error && <span className="text-red-500">{f.error}</span>}
                </div>
              ))}
            </div>
          )}

          {job.error && <p className="text-red-400 text-xs">{job.error}</p>}
        </div>
      )}
    </div>
  );
}
