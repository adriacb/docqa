"use client";

import { useState, useEffect } from "react";
import { listDocuments, deleteDocument, type Document } from "@/lib/api";
import { Trash2, RefreshCw, FileText } from "lucide-react";

export default function DocumentsPage() {
  const [docs, setDocs] = useState<Document[]>([]);
  const [loading, setLoading] = useState(true);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function load() {
    setLoading(true);
    setError(null);
    try {
      setDocs(await listDocuments());
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => { load(); }, []);

  async function handleDelete(docId: string) {
    if (!confirm(`¿Eliminar "${docId}" del índice?`)) return;
    setDeleting(docId);
    try {
      await deleteDocument(docId);
      setDocs((prev) => prev.filter((d) => d.doc_id !== docId));
    } catch (err) {
      setError(String(err));
    } finally {
      setDeleting(null);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-2xl font-bold">Documentos ingestados</h1>
        <button
          onClick={load}
          disabled={loading}
          className="flex items-center gap-2 text-sm text-zinc-400 hover:text-zinc-100 transition-colors"
        >
          <RefreshCw size={14} className={loading ? "animate-spin" : ""} />
          Actualizar
        </button>
      </div>

      {error && (
        <div className="bg-red-950 border border-red-800 text-red-300 rounded-lg p-3 text-sm">{error}</div>
      )}

      {loading ? (
        <div className="text-zinc-500 text-sm">Cargando…</div>
      ) : docs.length === 0 ? (
        <div className="text-zinc-500 text-sm">No hay documentos ingestados.</div>
      ) : (
        <div className="space-y-2">
          <p className="text-zinc-500 text-xs">{docs.length} documento(s)</p>
          {docs.map((doc) => (
            <div
              key={doc.doc_id}
              className="flex items-center gap-3 bg-zinc-900 border border-zinc-800 rounded-lg px-4 py-3"
            >
              <FileText size={18} className="text-zinc-500 flex-shrink-0" />
              <div className="flex-1 min-w-0">
                <p className="text-sm text-zinc-200 truncate">{doc.filename}</p>
                <p className="text-xs text-zinc-500">{doc.page_count} páginas · {doc.doc_id}</p>
              </div>
              <button
                onClick={() => handleDelete(doc.doc_id)}
                disabled={deleting === doc.doc_id}
                className="text-zinc-600 hover:text-red-400 transition-colors disabled:opacity-40"
                title="Eliminar del índice"
              >
                <Trash2 size={15} />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
