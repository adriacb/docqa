"use client";

import { useState, useRef, useEffect, useCallback } from "react";
import {
  streamChat,
  fetchChatSkills,
  pageImageUrl,
  listChatSessions,
  getChatSession,
  putChatSession,
  deleteChatSession,
  type ChatSSEEvent,
  type ChatSkill,
  type ChatSessionMeta,
} from "@/lib/api";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Send,
  Search,
  FileText,
  Plus,
  Loader2,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Eye,
  X,
  Layers,
  History,
  Trash2,
  Square,
  Copy,
  Check,
  Globe,
} from "lucide-react";
import PageLightbox from "@/components/PageLightbox";
import { ScorePill, cn } from "@/components/ui";

// ------------------------------------------------------------------ //
// Types                                                                //
// ------------------------------------------------------------------ //

type ToolCallStatus = "running" | "done";

interface ParsedResult {
  index: number;
  filename: string;
  pageNum: number;
  docId: string;
  score: number;
  section?: string;
  snippet?: string;
}

interface ToolCall {
  tool: string;
  args: Record<string, unknown>;
  call_id?: string;
  status: ToolCallStatus;
  rawResult?: string;
  results?: ParsedResult[];
  elapsed_s?: number;
}

interface Message {
  role: "user" | "assistant";
  content: string;
  toolCalls: ToolCall[];
  done: boolean;
  total_s?: number;
  error?: { detail: string; traceback?: string };
}

interface PinnedPage {
  docId: string;
  pageNum: number;
  filename: string;
  query: string;
}

// ------------------------------------------------------------------ //
// Helpers                                                             //
// ------------------------------------------------------------------ //

function uid(): string {
  return Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
}

function parseResults(raw: string): ParsedResult[] {
  const blocks = raw.split(/\n---\n/);
  const results: ParsedResult[] = [];

  for (const block of blocks) {
    const lines = block.trim().split("\n");
    if (!lines.length) continue;

    const m = lines[0].match(/^\[(\d+)\] (.+?) \(pág\. (\d+), score=([\d.]+)\)/);
    if (!m) continue;

    const result: Partial<ParsedResult> = {
      index: parseInt(m[1]),
      filename: m[2].trim(),
      pageNum: parseInt(m[3]),
      score: parseFloat(m[4]),
      docId: m[2].trim().replace(/\.pdf$/i, ""),
    };

    const textLines: string[] = [];
    for (const line of lines.slice(1)) {
      if (line.startsWith("    Sección:")) {
        result.section = line.replace("    Sección:", "").trim();
      } else if (line.trim()) {
        textLines.push(line.trim());
      }
    }

    if (textLines.length) {
      const joined = textLines.join(" ");
      result.snippet = joined.length > 220 ? joined.slice(0, 220) + "…" : joined;
    }

    results.push(result as ParsedResult);
  }
  return results;
}

// ------------------------------------------------------------------ //
// Markdown renderer                                                    //
// ------------------------------------------------------------------ //

function MdContent({ content }: { content: string }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      components={{
        p: ({ children }) => <p className="mb-2 last:mb-0">{children}</p>,
        strong: ({ children }) => <strong className="font-semibold text-fg">{children}</strong>,
        em: ({ children }) => <em className="italic text-muted">{children}</em>,
        code: ({ children, className }) => {
          const isBlock = className?.includes("language-");
          return isBlock ? (
            <pre className="bg-surface-3 rounded-lg p-3 my-2 overflow-x-auto text-xs font-mono text-fg">
              <code>{children}</code>
            </pre>
          ) : (
            <code className="bg-surface-3 px-1.5 py-0.5 rounded text-xs font-mono text-fg">{children}</code>
          );
        },
        ul: ({ children }) => <ul className="list-disc list-inside space-y-1 mb-2">{children}</ul>,
        ol: ({ children }) => <ol className="list-decimal list-inside space-y-1 mb-2">{children}</ol>,
        li: ({ children }) => <li className="text-sm">{children}</li>,
        h1: ({ children }) => <h1 className="text-base font-bold text-fg mb-2">{children}</h1>,
        h2: ({ children }) => <h2 className="text-sm font-bold text-fg mb-1.5">{children}</h2>,
        h3: ({ children }) => <h3 className="text-sm font-semibold text-fg mb-1">{children}</h3>,
        blockquote: ({ children }) => (
          <blockquote className="border-l-2 border-line-strong pl-3 italic text-muted my-2">{children}</blockquote>
        ),
        a: ({ href, children }) => (
          <a href={href} className="text-accent-hi underline hover:text-accent" target="_blank" rel="noreferrer">
            {children}
          </a>
        ),
        hr: () => <hr className="border-line my-3" />,
        table: ({ children }) => (
          <div className="overflow-x-auto my-2">
            <table className="text-xs border-collapse w-full">{children}</table>
          </div>
        ),
        th: ({ children }) => (
          <th className="border border-line px-2 py-1 bg-surface-3 text-left font-semibold">{children}</th>
        ),
        td: ({ children }) => <td className="border border-line px-2 py-1">{children}</td>,
      }}
    >
      {content}
    </ReactMarkdown>
  );
}

// ------------------------------------------------------------------ //
// ErrorBlock                                                          //
// ------------------------------------------------------------------ //

function ErrorBlock({ detail, traceback }: { detail: string; traceback?: string }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="mt-2 rounded-xl border border-danger/40 bg-danger-soft overflow-hidden text-sm">
      <div className="flex items-start gap-2 px-3 py-2.5">
        <span className="text-danger flex-shrink-0 mt-0.5">⚠</span>
        <span className="text-danger flex-1">{detail}</span>
        {traceback && (
          <button onClick={() => setOpen((v) => !v)} className="text-[11px] text-danger/70 hover:text-danger underline flex-shrink-0">
            {open ? "ocultar" : "traceback"}
          </button>
        )}
      </div>
      {open && traceback && (
        <pre className="border-t border-danger/20 px-3 py-2 text-[11px] text-danger/80 font-mono overflow-x-auto whitespace-pre-wrap bg-black/20">
          {traceback}
        </pre>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ //
// CopyButton                                                          //
// ------------------------------------------------------------------ //

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        } catch {
          /* clipboard no disponible */
        }
      }}
      className="flex items-center gap-1 text-[11px] text-faint hover:text-fg transition-colors"
      title="Copiar respuesta"
    >
      {copied ? <Check size={12} className="text-ok" /> : <Copy size={12} />}
      {copied ? "Copiado" : "Copiar"}
    </button>
  );
}

// ------------------------------------------------------------------ //
// ToolCallTrace                                                        //
// ------------------------------------------------------------------ //

function ToolCallTrace({ tc, onPin }: { tc: ToolCall; onPin: (r: ParsedResult, query: string) => void }) {
  const [open, setOpen] = useState(false);
  const isSection = tc.tool === "get_section";
  const isWebSearch = tc.tool === "web_search";
  const isWebFetch = tc.tool === "web_fetch";
  const isWeb = isWebSearch || isWebFetch;
  const searchQuery = String(tc.args.section ?? tc.args.query ?? tc.args.url ?? "");
  const verbRunning = isWebSearch
    ? "Buscando en la web…"
    : isWebFetch
    ? "Leyendo página…"
    : isSection
    ? "Leyendo sección"
    : "Buscando…";
  const verbDone = isWebSearch ? "Web" : isWebFetch ? "Página" : isSection ? "Sección" : "Buscó";

  return (
    <div className="my-1.5 rounded-xl border border-line bg-surface-2 overflow-hidden text-sm">
      <button
        className="w-full flex items-center gap-2.5 px-3 py-2 text-left hover:bg-surface-3 transition-colors"
        onClick={() => setOpen((v) => !v)}
      >
        {tc.status === "running" ? (
          <Loader2 size={13} className="text-accent flex-shrink-0 animate-spin" />
        ) : (
          <CheckCircle2 size={13} className="text-ok flex-shrink-0" />
        )}
        <div className="flex-1 min-w-0 flex items-baseline gap-1.5 overflow-hidden">
          <span className="text-faint text-xs flex-shrink-0">{tc.status === "running" ? verbRunning : verbDone}</span>
          <span className="text-muted text-xs italic truncate">&ldquo;{searchQuery}&rdquo;</span>
        </div>
        {tc.status === "done" && (
          <span className="text-[11px] text-faint flex-shrink-0 flex items-center gap-1.5">
            {!isWeb && (
              <span>
                {tc.results?.length ?? 0} doc{tc.results?.length !== 1 ? "s" : ""}
              </span>
            )}
            {tc.elapsed_s !== undefined && <span className="text-faint/60">{tc.elapsed_s}s</span>}
          </span>
        )}
        {tc.status === "done" &&
          (open ? <ChevronUp size={12} className="text-faint" /> : <ChevronDown size={12} className="text-faint" />)}
      </button>

      {tc.status === "done" && open && isWeb && (
        <div className="border-t border-line p-3">
          <p className="text-[11px] text-faint leading-relaxed whitespace-pre-wrap line-clamp-[12]">
            {tc.rawResult?.slice(0, 1200) || "Sin contenido."}
          </p>
        </div>
      )}

      {tc.status === "done" && open && !isWeb && (
        <div className="border-t border-line">
          {tc.results && tc.results.length > 0 ? (
            <ul className="divide-y divide-line/50">
              {tc.results.map((r, ri) => (
                <li
                  key={`${r.docId}-${r.pageNum}-${ri}`}
                  className="flex flex-col gap-1 px-3 py-2 hover:bg-surface-3 transition-colors group"
                >
                  <div className="flex items-center gap-2.5">
                    <FileText size={11} className="text-faint flex-shrink-0" />
                    <div className="flex-1 min-w-0">
                      <span className="text-muted text-xs font-medium truncate block">{r.filename}</span>
                      <span className="text-faint text-[11px]">
                        pág. {r.pageNum}
                        {r.section && (
                          <>
                            {" · "}
                            <span className="text-muted">{r.section}</span>
                          </>
                        )}
                      </span>
                    </div>
                    <ScorePill score={r.score} />
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onPin(r, searchQuery);
                      }}
                      className="opacity-0 group-hover:opacity-100 transition-opacity flex items-center gap-1 text-[11px] text-accent-hi hover:text-accent flex-shrink-0"
                    >
                      <Eye size={11} /> ver
                    </button>
                  </div>
                  {r.snippet && (
                    <p className="text-[11px] text-faint leading-relaxed pl-[19px] line-clamp-2">{r.snippet}</p>
                  )}
                </li>
              ))}
            </ul>
          ) : (
            <p className="px-3 py-2.5 text-xs text-faint italic">Sin resultados relevantes.</p>
          )}
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ //
// Page preview panel (right side)                                     //
// ------------------------------------------------------------------ //

function PagePanel({
  pinned,
  onClose,
  onOpenLightbox,
}: {
  pinned: PinnedPage;
  onClose: () => void;
  onOpenLightbox: () => void;
}) {
  return (
    <div className="flex flex-col h-full border-l border-line bg-surface">
      <div className="flex items-center gap-2 px-3 py-2 border-b border-line flex-shrink-0">
        <FileText size={13} className="text-faint" />
        <div className="flex-1 min-w-0">
          <p className="text-xs text-fg font-medium truncate">{pinned.filename}</p>
          <p className="text-[11px] text-faint">pág. {pinned.pageNum}</p>
        </div>
        <button
          onClick={onOpenLightbox}
          className="text-[11px] text-accent-hi hover:text-accent flex items-center gap-1 flex-shrink-0"
          title="Abrir en pantalla completa"
        >
          <Layers size={12} /> heatmap
        </button>
        <button onClick={onClose} className="text-faint hover:text-fg transition-colors flex-shrink-0 ml-1">
          <X size={14} />
        </button>
      </div>
      <div className="flex-1 overflow-auto p-2">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={pageImageUrl(pinned.docId, pinned.pageNum)}
          alt={`${pinned.filename} pág. ${pinned.pageNum}`}
          className="w-full rounded-lg shadow-lg"
        />
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ //
// Main chat page                                                       //
// ------------------------------------------------------------------ //

export default function ChatPage() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [historyJson, setHistoryJson] = useState<string | undefined>();
  const [skills, setSkills] = useState<ChatSkill[]>([]);
  const [enabledSkills, setEnabledSkills] = useState<Set<string>>(new Set());
  const [k, setK] = useState(4);
  const [pinned, setPinned] = useState<PinnedPage | null>(null);
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const [showHistory, setShowHistory] = useState(false);
  const sessionIdRef = useRef<string | null>(null);
  const createdAtRef = useRef<number | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true); // ¿el usuario está pegado abajo?
  const abortRef = useRef<AbortController | null>(null);

  const [sessions, setSessions] = useState<ChatSessionMeta[]>([]);

  // Load the saved-conversation index from the server (durable, with traces).
  useEffect(() => {
    listChatSessions()
      .then(setSessions)
      .catch(() => {});
  }, []);

  // Auto-scroll solo si el usuario no ha subido a leer.
  useEffect(() => {
    if (stickRef.current) bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleScroll = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  }, []);

  // Load the agent's toggleable skills (web, reranker, …) from the backend registry.
  useEffect(() => {
    fetchChatSkills()
      .then((s) => {
        setSkills(s);
        setEnabledSkills(new Set(s.filter((x) => x.default_on).map((x) => x.id)));
      })
      .catch(() => {});
  }, []);

  const toggleSkill = useCallback((id: string) => {
    setEnabledSkills((prev) => {
      const n = new Set(prev);
      n.has(id) ? n.delete(id) : n.add(id);
      return n;
    });
  }, []);

  // persist session (full transcript incl. tool-call traces) on each completed turn
  useEffect(() => {
    if (!messages.length) return;
    if (!messages[messages.length - 1]?.done) return;
    if (!sessionIdRef.current) sessionIdRef.current = uid();
    if (createdAtRef.current == null) createdAtRef.current = Date.now();
    const id = sessionIdRef.current;
    const firstUser = messages.find((m) => m.role === "user");
    const meta: ChatSessionMeta = {
      id,
      title: firstUser?.content.slice(0, 60) || "Conversación",
      createdAt: createdAtRef.current,
      updatedAt: Date.now(),
    };
    putChatSession({ ...meta, historyJson, transcript: messages }).catch(() => {});
    setSessions((prev) => [meta, ...prev.filter((s) => s.id !== id)]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [messages]);

  const handlePin = useCallback((r: ParsedResult, query: string) => {
    setPinned({ docId: r.docId, pageNum: r.pageNum, filename: r.filename, query });
    setLightboxOpen(false);
  }, []);

  const sendMessage = useCallback(async () => {
    const text = input.trim();
    if (!text || streaming) return;
    setInput("");
    setStreaming(true);
    stickRef.current = true; // al enviar, vuelve a seguir el final
    const controller = new AbortController();
    abortRef.current = controller;
    setMessages((prev) => [
      ...prev,
      { role: "user", content: text, toolCalls: [], done: true },
      { role: "assistant", content: "", toolCalls: [], done: false },
    ]);
    try {
      for await (const event of streamChat(
        { message: text, history_json: historyJson, skills: [...enabledSkills], k },
        controller.signal
      )) {
        handleEvent(event);
      }
    } catch (err) {
      const aborted = controller.signal.aborted;
      setMessages((prev) => {
        const msgs = [...prev];
        const last = msgs[msgs.length - 1];
        msgs[msgs.length - 1] = {
          ...last,
          content: aborted ? last.content : `⚠️ ${String(err)}`,
          done: true,
        };
        return msgs;
      });
    } finally {
      abortRef.current = null;
      setStreaming(false);
      inputRef.current?.focus();
    }
  }, [input, streaming, historyJson, enabledSkills, k]);

  const stopStreaming = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  function handleEvent(event: ChatSSEEvent) {
    if (event.type === "text") {
      setMessages((prev) => {
        const msgs = [...prev];
        const last = msgs[msgs.length - 1];
        msgs[msgs.length - 1] = { ...last, content: last.content + event.content };
        return msgs;
      });
    } else if (event.type === "tool_call") {
      setMessages((prev) => {
        const msgs = [...prev];
        const last = msgs[msgs.length - 1];
        msgs[msgs.length - 1] = {
          ...last,
          toolCalls: [...last.toolCalls, { tool: event.tool, args: event.args, call_id: event.call_id, status: "running" }],
        };
        return msgs;
      });
    } else if (event.type === "tool_result") {
      const parsed = parseResults(event.content);
      setMessages((prev) => {
        const msgs = [...prev];
        const last = msgs[msgs.length - 1];
        const tcs = [...last.toolCalls];
        let idx = tcs.length - 1;
        if (event.call_id) {
          for (let i = tcs.length - 1; i >= 0; i--) {
            if (tcs[i].call_id === event.call_id) {
              idx = i;
              break;
            }
          }
        }
        if (idx >= 0) {
          tcs[idx] = { ...tcs[idx], status: "done", rawResult: event.content, results: parsed, elapsed_s: event.elapsed_s };
        }
        msgs[msgs.length - 1] = { ...last, toolCalls: tcs };
        return msgs;
      });
    } else if (event.type === "done") {
      setHistoryJson(event.history);
      setMessages((prev) => {
        const msgs = [...prev];
        msgs[msgs.length - 1] = { ...msgs[msgs.length - 1], done: true, total_s: event.total_s };
        return msgs;
      });
    } else if (event.type === "error") {
      setMessages((prev) => {
        const msgs = [...prev];
        msgs[msgs.length - 1] = {
          ...msgs[msgs.length - 1],
          done: true,
          error: { detail: event.detail, traceback: event.traceback },
        };
        return msgs;
      });
    }
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  }

  function newChat() {
    setMessages([]);
    setHistoryJson(undefined);
    setInput("");
    setPinned(null);
    sessionIdRef.current = null;
    createdAtRef.current = null;
    inputRef.current?.focus();
  }

  async function loadSession(meta: ChatSessionMeta) {
    try {
      const full = await getChatSession(meta.id);
      // transcript is the full Message[] we persisted (incl. tool-call traces)
      setMessages(full.transcript as Message[]);
      setHistoryJson(full.historyJson);
      sessionIdRef.current = full.id;
      createdAtRef.current = full.createdAt;
      setShowHistory(false);
    } catch {
      /* sesión no disponible */
    }
  }

  async function removeSession(id: string) {
    try {
      await deleteChatSession(id);
    } catch {
      /* ignore */
    }
    setSessions((prev) => prev.filter((s) => s.id !== id));
    if (sessionIdRef.current === id) newChat();
  }

  return (
    <div className="flex h-full">
      {/* ── Left: chat ── */}
      <div className={cn("flex flex-col min-w-0 transition-all duration-300 px-6 py-5", pinned ? "flex-[3]" : "flex-1")}>
        {/* Header */}
        <div className="flex items-center justify-between mb-4 flex-shrink-0">
          <div>
            <h1 className="text-xl font-semibold tracking-tight text-fg">Chat</h1>
            <p className="text-xs text-faint mt-0.5">Agente ReAct — busca automáticamente cuando lo necesita</p>
          </div>
          <div className="flex items-center gap-2">
            <div className="flex items-center gap-2 text-xs text-muted bg-surface border border-line rounded-lg px-2.5 py-1.5">
              {skills.map((s) => {
                const on = enabledSkills.has(s.id);
                const Icon = s.id === "web" ? Globe : Layers;
                return (
                  <button
                    key={s.id}
                    onClick={() => toggleSkill(s.id)}
                    title={s.description}
                    className={cn(
                      "flex items-center gap-1.5 rounded-md px-2 py-1 border transition-colors",
                      on
                        ? "border-accent/50 bg-accent-soft text-accent-hi"
                        : "border-transparent text-muted hover:text-fg"
                    )}
                  >
                    <Icon size={12} /> {s.label}
                  </button>
                );
              })}
              <label className="flex items-center gap-1.5 pl-1">
                K:
                <input
                  type="number"
                  value={k}
                  min={1}
                  max={10}
                  onChange={(e) => setK(Number(e.target.value))}
                  className="w-10 bg-surface-2 border border-line rounded px-1 py-0.5 text-fg text-center"
                />
              </label>
            </div>
            <button
              onClick={() => setShowHistory((v) => !v)}
              className="text-faint hover:text-fg transition-colors p-2 relative"
              title="Historial de conversaciones"
            >
              <History size={15} />
            </button>
            <button onClick={newChat} className="text-faint hover:text-fg transition-colors p-2" title="Nueva conversación">
              <Plus size={16} />
            </button>
          </div>
        </div>

        {/* History panel */}
        {showHistory && (
          <div className="mb-3 rounded-xl border border-line bg-surface p-2 flex-shrink-0 max-h-48 overflow-y-auto">
            {sessions.length === 0 ? (
              <p className="text-xs text-faint p-2">No hay conversaciones guardadas.</p>
            ) : (
              sessions.map((s) => (
                <div key={s.id} className="flex items-center gap-2 rounded-lg px-2 py-1.5 hover:bg-surface-2 group">
                  <button onClick={() => loadSession(s)} className="flex-1 text-left min-w-0">
                    <p className="text-xs text-muted truncate">{s.title}</p>
                    <p className="text-[10px] text-faint">{new Date(s.updatedAt).toLocaleString()}</p>
                  </button>
                  <button
                    onClick={() => removeSession(s.id)}
                    className="text-faint hover:text-danger opacity-0 group-hover:opacity-100 transition"
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
              ))
            )}
          </div>
        )}

        {/* Messages */}
        <div ref={scrollRef} onScroll={handleScroll} className="flex-1 overflow-y-auto space-y-5 pr-2 min-h-0">
          {messages.length === 0 && (
            <div className="flex flex-col items-center justify-center h-full text-faint space-y-3">
              <Search size={40} className="opacity-25" />
              <p className="text-sm text-muted">Pregunta algo sobre los documentos ingestados</p>
              <div className="flex flex-wrap gap-2 mt-1 justify-center max-w-md">
                {["¿De qué trata el documento principal?", "Resume los puntos clave", "¿Qué requisitos se mencionan?"].map((s) => (
                  <button
                    key={s}
                    onClick={() => {
                      setInput(s);
                      inputRef.current?.focus();
                    }}
                    className="text-xs bg-surface border border-line rounded-full px-3 py-1.5 text-muted hover:text-fg hover:border-line-strong transition-colors"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((msg, i) => (
            <div key={i}>
              {msg.role === "user" ? (
                <div className="flex justify-end">
                  <div className="max-w-[75%]">
                    <p className="text-xs text-faint mb-1 text-right">Tú</p>
                    <div className="bg-accent text-white rounded-2xl rounded-tr-sm px-4 py-3 text-sm leading-relaxed">
                      {msg.content}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="flex justify-start">
                  <div className="max-w-[88%] w-full">
                    <p className="text-xs text-faint mb-1">Agente</p>

                    {msg.toolCalls.map((tc, ti) => (
                      <ToolCallTrace key={ti} tc={tc} onPin={handlePin} />
                    ))}

                    {msg.error && <ErrorBlock detail={msg.error.detail} traceback={msg.error.traceback} />}

                    {!msg.error && (msg.content || (msg.done && msg.toolCalls.length > 0)) && (
                      <div className="mt-2 bg-surface border border-line text-fg rounded-2xl rounded-tl-sm px-4 py-3 text-sm leading-relaxed">
                        {msg.content ? <MdContent content={msg.content} /> : <span className="text-faint italic">Pensando…</span>}
                        {!msg.done && <span className="inline-block w-1.5 h-4 bg-accent ml-0.5 animate-pulse rounded-sm align-middle" />}
                        {msg.done && msg.content && (
                          <div className="mt-2 flex items-center justify-between gap-2 border-t border-line/60 pt-2">
                            <CopyButton text={msg.content} />
                            {msg.total_s !== undefined && (
                              <span className="text-[11px] text-faint">{msg.total_s}s</span>
                            )}
                          </div>
                        )}
                      </div>
                    )}

                    {!msg.content && !msg.done && !msg.error && msg.toolCalls.length === 0 && (
                      <div className="flex items-center gap-2 text-xs text-faint mt-1">
                        <Loader2 size={13} className="animate-spin" /> Pensando…
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        {/* Input */}
        <div className="mt-4 flex-shrink-0">
          <div className="flex gap-2 bg-surface border border-line rounded-2xl p-2 focus-within:border-accent/50 transition-colors">
            <textarea
              ref={inputRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={streaming}
              placeholder="Escribe tu pregunta… (Enter para enviar, Shift+Enter para nueva línea)"
              rows={1}
              className="flex-1 bg-transparent resize-none text-sm text-fg placeholder-faint focus:outline-none px-2 py-1.5 max-h-32"
              style={{ fieldSizing: "content" } as React.CSSProperties}
            />
            {streaming ? (
              <button
                onClick={stopStreaming}
                className="flex-shrink-0 bg-danger/15 hover:bg-danger/25 border border-danger/30 text-danger rounded-xl px-3 py-2 transition-colors self-end"
                title="Detener generación"
              >
                <Square size={16} className="fill-current" />
              </button>
            ) : (
              <button
                onClick={sendMessage}
                disabled={!input.trim()}
                className="flex-shrink-0 bg-accent hover:bg-accent-hi disabled:opacity-40 disabled:cursor-not-allowed text-white rounded-xl px-3 py-2 transition-colors self-end"
              >
                <Send size={16} />
              </button>
            )}
          </div>
          <p className="text-xs text-faint mt-1 text-center">El agente puede buscar múltiples veces si lo necesita</p>
        </div>
      </div>

      {/* ── Right: page preview panel ── */}
      {pinned && (
        <div className="flex-[2] min-w-0">
          <PagePanel pinned={pinned} onClose={() => setPinned(null)} onOpenLightbox={() => setLightboxOpen(true)} />
        </div>
      )}

      {pinned && lightboxOpen && (
        <PageLightbox
          docId={pinned.docId}
          pageNum={pinned.pageNum}
          filename={pinned.filename}
          query={pinned.query}
          onClose={() => setLightboxOpen(false)}
        />
      )}
    </div>
  );
}
