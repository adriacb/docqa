"use client";

import { useState, useEffect } from "react";
import { listDocuments, deleteDocument, type Document } from "@/lib/api";
import { Trash2, RefreshCw, FileText, BookOpen } from "lucide-react";
import { Page, PageHeader, Card, Button, EmptyState, ErrorBanner } from "@/components/ui";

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

  useEffect(() => {
    load();
  }, []);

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

  const totalPages = docs.reduce((a, d) => a + d.page_count, 0);

  return (
    <Page>
      <PageHeader
        icon={BookOpen}
        title="Documentos"
        subtitle={`${docs.length} documentos · ${totalPages} páginas indexadas`}
        actions={
          <Button variant="ghost" size="sm" onClick={load} loading={loading}>
            {!loading && <RefreshCw size={14} />} Actualizar
          </Button>
        }
      />

      {error && <ErrorBanner message={error} />}

      {loading ? (
        <div className="space-y-2">
          {[...Array(3)].map((_, i) => (
            <div key={i} className="h-14 rounded-xl bg-surface border border-line shimmer" />
          ))}
        </div>
      ) : docs.length === 0 ? (
        <EmptyState icon={FileText} title="No hay documentos ingestados" hint="Súbelos desde la pestaña Ingesta" />
      ) : (
        <div className="space-y-2">
          {docs.map((doc) => (
            <Card
              key={doc.doc_id}
              className="flex items-center gap-3 px-4 py-3 hover:border-line-strong transition-colors group"
            >
              <div className="rounded-lg bg-surface-2 border border-line p-2 text-faint flex-shrink-0">
                <FileText size={16} />
              </div>
              <div className="flex-1 min-w-0">
                <p className="text-sm text-fg truncate">{doc.filename}</p>
                <p className="text-xs text-faint">
                  {doc.page_count} páginas · <span className="font-mono">{doc.doc_id}</span>
                </p>
              </div>
              <button
                onClick={() => handleDelete(doc.doc_id)}
                disabled={deleting === doc.doc_id}
                className="text-faint hover:text-danger transition-colors disabled:opacity-40 opacity-0 group-hover:opacity-100"
                title="Eliminar del índice"
              >
                <Trash2 size={15} />
              </button>
            </Card>
          ))}
        </div>
      )}
    </Page>
  );
}
