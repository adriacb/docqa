"use client";

import { useState, useEffect, useCallback } from "react";
import {
  listAuditDocuments,
  listAuditSections,
  deleteAuditDocument,
  type AuditDocument,
} from "@/lib/api";
import { Trash2, RefreshCw, FileText, BookOpen, ListTree, ChevronRight, Loader2 } from "lucide-react";
import { Page, PageHeader, Card, Button, EmptyState, ErrorBanner, Badge, cn } from "@/components/ui";

// ------------------------------------------------------------------ //
// Section tree                                                        //
// ------------------------------------------------------------------ //

interface TreeNode {
  label: string;
  children: TreeNode[];
}

const SEP = " › ";

function buildTree(paths: string[]): TreeNode[] {
  const roots: TreeNode[] = [];
  for (const path of paths) {
    const parts = path.split(SEP).map((p) => p.trim()).filter(Boolean);
    let level = roots;
    for (const part of parts) {
      let node = level.find((n) => n.label === part);
      if (!node) {
        node = { label: part, children: [] };
        level.push(node);
      }
      level = node.children;
    }
  }
  return roots;
}

function TreeBranch({ nodes, depth = 0 }: { nodes: TreeNode[]; depth?: number }) {
  return (
    <ul className={cn(depth > 0 && "border-l border-line ml-[7px] pl-3")}>
      {nodes.map((n, i) => (
        <li key={i} className="py-0.5">
          <span className="flex items-center gap-1.5 text-xs">
            <ChevronRight size={11} className="text-faint flex-shrink-0" />
            <span className={cn(depth === 0 ? "text-muted font-medium" : "text-faint")}>{n.label}</span>
          </span>
          {n.children.length > 0 && <TreeBranch nodes={n.children} depth={depth + 1} />}
        </li>
      ))}
    </ul>
  );
}

// ------------------------------------------------------------------ //
// Page                                                                //
// ------------------------------------------------------------------ //

export default function DocumentsPage() {
  const [docs, setDocs] = useState<AuditDocument[]>([]);
  const [loading, setLoading] = useState(true);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<string | null>(null);
  const [sections, setSections] = useState<Record<string, string[]>>({});
  const [loadingSections, setLoadingSections] = useState<string | null>(null);

  async function load() {
    setLoading(true);
    setError(null);
    try {
      setDocs(await listAuditDocuments());
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    // carga inicial; load() gestiona su propio estado de loading/error
    // eslint-disable-next-line react-hooks/set-state-in-effect
    load();
  }, []);

  const toggleExpand = useCallback(
    async (docId: string) => {
      if (expanded === docId) {
        setExpanded(null);
        return;
      }
      setExpanded(docId);
      if (sections[docId]) return; // ya cacheado
      setLoadingSections(docId);
      try {
        const secs = await listAuditSections(docId);
        setSections((prev) => ({ ...prev, [docId]: secs }));
      } catch (err) {
        setError(String(err));
      } finally {
        setLoadingSections(null);
      }
    },
    [expanded, sections]
  );

  async function handleDelete(docId: string) {
    if (!confirm(`¿Eliminar "${docId}" del índice?`)) return;
    setDeleting(docId);
    try {
      await deleteAuditDocument(docId);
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
        subtitle={`${docs.length} documentos · ${totalPages} páginas · índice que consulta el chat`}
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
        <EmptyState icon={FileText} title="No hay documentos ingestados" hint="Súbelos desde Ingesta (modo Auditoría)" />
      ) : (
        <div className="space-y-2">
          {docs.map((doc) => {
            const hasStructure = doc.section_count > 0;
            const isOpen = expanded === doc.doc_id;
            return (
              <Card key={doc.doc_id} className="overflow-hidden">
                <div className="flex items-center gap-3 px-4 py-3 hover:border-line-strong transition-colors group">
                  <button
                    onClick={() => hasStructure && toggleExpand(doc.doc_id)}
                    disabled={!hasStructure}
                    className={cn(
                      "rounded-lg bg-surface-2 border border-line p-2 text-faint flex-shrink-0 transition-colors",
                      hasStructure && "hover:text-accent-hi hover:border-accent/40 cursor-pointer",
                      !hasStructure && "cursor-default"
                    )}
                    title={hasStructure ? "Ver secciones" : "Documento sin jerarquía"}
                  >
                    {hasStructure ? (
                      <ChevronRight size={16} className={cn("transition-transform", isOpen && "rotate-90")} />
                    ) : (
                      <FileText size={16} />
                    )}
                  </button>
                  <div className="flex-1 min-w-0">
                    <p className="text-sm text-fg truncate">{doc.filename}</p>
                    <p className="text-xs text-faint">
                      {doc.page_count} págs · {doc.chunk_count} chunks · <span className="font-mono">{doc.doc_id}</span>
                    </p>
                  </div>
                  {hasStructure ? (
                    <Badge tone="accent" className="flex-shrink-0">
                      <ListTree size={11} /> {doc.section_count} secciones
                    </Badge>
                  ) : (
                    <Badge tone="neutral" className="flex-shrink-0">
                      plano
                    </Badge>
                  )}
                  <button
                    onClick={() => handleDelete(doc.doc_id)}
                    disabled={deleting === doc.doc_id}
                    className="text-faint hover:text-danger transition-colors disabled:opacity-40 opacity-0 group-hover:opacity-100"
                    title="Eliminar del índice"
                  >
                    <Trash2 size={15} />
                  </button>
                </div>

                {isOpen && (
                  <div className="border-t border-line bg-surface-2/40 px-4 py-3">
                    {loadingSections === doc.doc_id ? (
                      <div className="flex items-center gap-2 text-xs text-faint">
                        <Loader2 size={13} className="animate-spin" /> Cargando jerarquía…
                      </div>
                    ) : sections[doc.doc_id]?.length ? (
                      <TreeBranch nodes={buildTree(sections[doc.doc_id])} />
                    ) : (
                      <p className="text-xs text-faint italic">Sin secciones nombradas.</p>
                    )}
                  </div>
                )}
              </Card>
            );
          })}
        </div>
      )}
    </Page>
  );
}
