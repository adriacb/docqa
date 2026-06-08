"use client";

import { useState, useRef, useEffect, useCallback } from "react";
import { streamChat, pageImageUrl, fetchHeatmap, type ChatSSEEvent } from "@/lib/api";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Send,
  Search,
  FileText,
  RotateCcw,
  Loader2,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Eye,
  X,
  Layers,
} from "lucide-react";
import PageLightbox from "@/components/PageLightbox";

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
  snippet?: string;   // primeras líneas del texto extraído por PyMuPDF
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

function parseResults(raw: string): ParsedResult[] {
  // Dividir por bloques separados por "---"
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

    // Líneas del header (sección, etc.) vs líneas de texto de la página
    const textLines: string[] = [];
    for (const line of lines.slice(1)) {
      if (line.startsWith("    Sección:")) {
        result.section = line.replace("    Sección:", "").trim();
      } else if (line.trim()) {
        textLines.push(line.trim());
      }
    }

    // Snippet: primeras ~200 chars del texto extraído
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
        strong: ({ children }) => <strong className="font-semibold text-white">{children}</strong>,
        em: ({ children }) => <em className="italic text-zinc-300">{children}</em>,
        code: ({ children, className }) => {
          const isBlock = className?.includes("language-");
          return isBlock ? (
            <pre className="bg-zinc-800 rounded-lg p-3 my-2 overflow-x-auto text-xs font-mono text-zinc-200">
              <code>{children}</code>
            </pre>
          ) : (
            <code className="bg-zinc-800 px-1.5 py-0.5 rounded text-xs font-mono text-zinc-200">
              {children}
            </code>
          );
        },
        ul: ({ children }) => <ul className="list-disc list-inside space-y-1 mb-2 text-zinc-200">{children}</ul>,
        ol: ({ children }) => <ol className="list-decimal list-inside space-y-1 mb-2 text-zinc-200">{children}</ol>,
        li: ({ children }) => <li className="text-sm">{children}</li>,
        h1: ({ children }) => <h1 className="text-base font-bold text-white mb-2">{children}</h1>,
        h2: ({ children }) => <h2 className="text-sm font-bold text-white mb-1.5">{children}</h2>,
        h3: ({ children }) => <h3 className="text-sm font-semibold text-zinc-200 mb-1">{children}</h3>,
        blockquote: ({ children }) => (
          <blockquote className="border-l-2 border-zinc-600 pl-3 italic text-zinc-400 my-2">
            {children}
          </blockquote>
        ),
        a: ({ href, children }) => (
          <a href={href} className="text-blue-400 underline hover:text-blue-300" target="_blank" rel="noreferrer">
            {children}
          </a>
        ),
        hr: () => <hr className="border-zinc-700 my-3" />,
        table: ({ children }) => (
          <div className="overflow-x-auto my-2">
            <table className="text-xs border-collapse w-full">{children}</table>
          </div>
        ),
        th: ({ children }) => <th className="border border-zinc-700 px-2 py-1 bg-zinc-800 text-left font-semibold">{children}</th>,
        td: ({ children }) => <td className="border border-zinc-700 px-2 py-1">{children}</td>,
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
    <div className="mt-2 rounded-xl border border-red-900/60 bg-red-950/30 overflow-hidden text-sm">
      <div className="flex items-start gap-2 px-3 py-2.5">
        <span className="text-red-400 flex-shrink-0 mt-0.5">⚠</span>
        <span className="text-red-300 flex-1">{detail}</span>
        {traceback && (
          <button
            onClick={() => setOpen((v) => !v)}
            className="text-[11px] text-red-600 hover:text-red-400 flex-shrink-0 underline"
          >
            {open ? "ocultar" : "traceback"}
          </button>
        )}
      </div>
      {open && traceback && (
        <pre className="border-t border-red-900/40 px-3 py-2 text-[11px] text-red-400/80 font-mono overflow-x-auto whitespace-pre-wrap bg-black/20">
          {traceback}
        </pre>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ //
// ScorePill                                                           //
// ------------------------------------------------------------------ //

function ScorePill({ score }: { score: number }) {
  const hue = Math.round(Math.min(score * 180, 120));
  return (
    <span
      className="text-[10px] font-mono px-1.5 py-0.5 rounded-full border"
      style={{
        color: `hsl(${hue},70%,60%)`,
        borderColor: `hsl(${hue},50%,30%)`,
        backgroundColor: `hsl(${hue},40%,10%)`,
      }}
    >
      {score.toFixed(3)}
    </span>
  );
}

// ------------------------------------------------------------------ //
// ToolCallTrace                                                        //
// ------------------------------------------------------------------ //

function ToolCallTrace({
  tc,
  onPin,
}: {
  tc: ToolCall;
  onPin: (r: ParsedResult, query: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const searchQuery = String(tc.args.query ?? "");

  return (
    <div className="my-1.5 rounded-xl border border-zinc-700/60 bg-zinc-950 overflow-hidden text-sm">
      {/* Header */}
      <button
        className="w-full flex items-center gap-2.5 px-3 py-2 text-left hover:bg-zinc-900/60 transition-colors"
        onClick={() => setOpen((v) => !v)}
      >
        {tc.status === "running" ? (
          <Loader2 size={13} className="text-blue-400 flex-shrink-0 animate-spin" />
        ) : (
          <CheckCircle2 size={13} className="text-emerald-400 flex-shrink-0" />
        )}

        <div className="flex-1 min-w-0 flex items-baseline gap-1.5 overflow-hidden">
          <span className="text-zinc-500 text-xs flex-shrink-0">
            {tc.status === "running" ? "Buscando…" : "Buscó"}
          </span>
          <span className="text-zinc-300 text-xs italic truncate">
            &ldquo;{searchQuery}&rdquo;
          </span>
        </div>

        {tc.status === "done" && (
          <span className="text-[11px] text-zinc-600 flex-shrink-0 flex items-center gap-1.5">
            <span>{tc.results?.length ?? 0} doc{tc.results?.length !== 1 ? "s" : ""}</span>
            {tc.elapsed_s !== undefined && (
              <span className="text-zinc-700">{tc.elapsed_s}s</span>
            )}
          </span>
        )}

        {tc.status === "done" && (
          open
            ? <ChevronUp size={12} className="text-zinc-600 flex-shrink-0" />
            : <ChevronDown size={12} className="text-zinc-600 flex-shrink-0" />
        )}
      </button>

      {/* Results */}
      {tc.status === "done" && open && (
        <div className="border-t border-zinc-800/60">
          {tc.results && tc.results.length > 0 ? (
            <ul className="divide-y divide-zinc-800/40">
              {tc.results.map((r) => (
                <li
                  key={`${r.docId}-${r.pageNum}`}
                  className="flex flex-col gap-1 px-3 py-2 hover:bg-zinc-900/50 transition-colors group"
                >
                  <div className="flex items-center gap-2.5">
                    <FileText size={11} className="text-zinc-600 flex-shrink-0" />
                    <div className="flex-1 min-w-0">
                      <span className="text-zinc-300 text-xs font-medium truncate block">
                        {r.filename}
                      </span>
                      <span className="text-zinc-600 text-[11px]">
                        pág. {r.pageNum}
                        {r.section && (
                          <> · <span className="text-zinc-500">{r.section}</span></>
                        )}
                      </span>
                    </div>
                    <ScorePill score={r.score} />
                    <button
                      onClick={(e) => { e.stopPropagation(); onPin(r, searchQuery); }}
                      className="opacity-0 group-hover:opacity-100 transition-opacity flex items-center gap-1 text-[11px] text-blue-400 hover:text-blue-300 flex-shrink-0"
                    >
                      <Eye size={11} />
                      ver
                    </button>
                  </div>
                  {r.snippet && (
                    <p className="text-[11px] text-zinc-600 leading-relaxed pl-[19px] line-clamp-2">
                      {r.snippet}
                    </p>
                  )}
                </li>
              ))}
            </ul>
          ) : (
            <p className="px-3 py-2.5 text-xs text-zinc-600 italic">Sin resultados relevantes.</p>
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
    <div className="flex flex-col h-full border-l border-zinc-800 bg-zinc-950">
      {/* Panel header */}
      <div className="flex items-center gap-2 px-3 py-2 border-b border-zinc-800 flex-shrink-0">
        <FileText size={13} className="text-zinc-500" />
        <div className="flex-1 min-w-0">
          <p className="text-xs text-zinc-300 font-medium truncate">{pinned.filename}</p>
          <p className="text-[11px] text-zinc-600">pág. {pinned.pageNum}</p>
        </div>
        <button
          onClick={onOpenLightbox}
          className="text-[11px] text-blue-400 hover:text-blue-300 flex items-center gap-1 flex-shrink-0"
          title="Abrir en pantalla completa"
        >
          <Layers size={12} />
          heatmap
        </button>
        <button
          onClick={onClose}
          className="text-zinc-600 hover:text-zinc-300 transition-colors flex-shrink-0 ml-1"
        >
          <X size={14} />
        </button>
      </div>

      {/* Image */}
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
  const [useReranker, setUseReranker] = useState(false);
  const [useCtxExp, setUseCtxExp] = useState(true);
  const [k, setK] = useState(4);
  const [pinned, setPinned] = useState<PinnedPage | null>(null);
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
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

    setMessages((prev) => [
      ...prev,
      { role: "user", content: text, toolCalls: [], done: true },
      { role: "assistant", content: "", toolCalls: [], done: false },
    ]);

    try {
      for await (const event of streamChat({
        message: text,
        history_json: historyJson,
        use_reranker: useReranker,
        use_context_exp: useCtxExp,
        k,
      })) {
        handleEvent(event);
      }
    } catch (err) {
      setMessages((prev) => {
        const msgs = [...prev];
        msgs[msgs.length - 1] = { ...msgs[msgs.length - 1], content: `⚠️ ${String(err)}`, done: true };
        return msgs;
      });
    } finally {
      setStreaming(false);
      inputRef.current?.focus();
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [input, streaming, historyJson, useReranker, useCtxExp, k]);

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
        // match by call_id if available, otherwise update last running
        let idx = tcs.length - 1;
        if (event.call_id) {
          for (let i = tcs.length - 1; i >= 0; i--) {
            if (tcs[i].call_id === event.call_id) { idx = i; break; }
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

  function resetChat() {
    setMessages([]);
    setHistoryJson(undefined);
    setInput("");
    setPinned(null);
    inputRef.current?.focus();
  }

  function getPrecedingUserQuery(assistantIdx: number): string {
    for (let i = assistantIdx - 1; i >= 0; i--) {
      if (messages[i].role === "user") return messages[i].content;
    }
    return "";
  }

  return (
    <div className="flex h-[calc(100vh-3.5rem-4rem)] gap-0">
      {/* ── Left: chat ── */}
      <div className={`flex flex-col min-w-0 transition-all duration-300 ${pinned ? "flex-[3]" : "flex-1"}`}>
        {/* Header */}
        <div className="flex items-center justify-between mb-4 flex-shrink-0">
          <div>
            <h1 className="text-2xl font-bold">Chat con documentos</h1>
            <p className="text-xs text-zinc-500 mt-0.5">Agente ReAct — busca automáticamente cuando lo necesita</p>
          </div>
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-3 text-xs text-zinc-400 bg-zinc-900 border border-zinc-800 rounded-lg px-3 py-2">
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={useReranker} onChange={(e) => setUseReranker(e.target.checked)} className="accent-blue-500" />
                Argus
              </label>
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={useCtxExp} onChange={(e) => setUseCtxExp(e.target.checked)} className="accent-blue-500" />
                CtxExp
              </label>
              <label className="flex items-center gap-1.5">
                K:
                <input
                  type="number" value={k} min={1} max={10}
                  onChange={(e) => setK(Number(e.target.value))}
                  className="w-10 bg-zinc-800 border border-zinc-700 rounded px-1 py-0.5 text-zinc-200 text-center"
                />
              </label>
            </div>
            <button onClick={resetChat} className="text-zinc-500 hover:text-zinc-300 transition-colors p-2" title="Nueva conversación">
              <RotateCcw size={14} />
            </button>
          </div>
        </div>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto space-y-5 pr-2 min-h-0">
          {messages.length === 0 && (
            <div className="flex flex-col items-center justify-center h-full text-zinc-600 space-y-3">
              <Search size={40} className="opacity-30" />
              <p className="text-sm">Pregunta algo sobre los documentos ingestados</p>
              <div className="flex flex-wrap gap-2 mt-1">
                {["¿De qué trata el documento principal?", "Resume los puntos clave", "¿Qué requisitos se mencionan?"].map((s) => (
                  <button
                    key={s}
                    onClick={() => { setInput(s); inputRef.current?.focus(); }}
                    className="text-xs bg-zinc-900 border border-zinc-800 rounded-full px-3 py-1.5 text-zinc-400 hover:text-zinc-200 hover:border-zinc-600 transition-colors"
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
                    <p className="text-xs text-zinc-600 mb-1 text-right">Tú</p>
                    <div className="bg-blue-600 text-white rounded-2xl rounded-tr-sm px-4 py-3 text-sm leading-relaxed">
                      {msg.content}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="flex justify-start">
                  <div className="max-w-[88%] w-full">
                    <p className="text-xs text-zinc-600 mb-1">Agente</p>

                    {/* Tool call traces */}
                    {msg.toolCalls.map((tc, ti) => (
                      <ToolCallTrace
                        key={ti}
                        tc={tc}
                        onPin={handlePin}
                      />
                    ))}

                    {/* Error block */}
                    {msg.error && (
                      <ErrorBlock detail={msg.error.detail} traceback={msg.error.traceback} />
                    )}

                    {/* Response bubble */}
                    {!msg.error && (msg.content || (msg.done && msg.toolCalls.length > 0)) && (
                      <div className="mt-2 bg-zinc-900 border border-zinc-800 text-zinc-200 rounded-2xl rounded-tl-sm px-4 py-3 text-sm leading-relaxed">
                        {msg.content ? (
                          <MdContent content={msg.content} />
                        ) : (
                          <span className="text-zinc-600 italic">Pensando…</span>
                        )}
                        {!msg.done && (
                          <span className="inline-block w-1.5 h-4 bg-blue-400 ml-0.5 animate-pulse rounded-sm align-middle" />
                        )}
                        {msg.done && msg.total_s !== undefined && (
                          <p className="mt-2 text-[11px] text-zinc-600 text-right">
                            {msg.total_s}s
                          </p>
                        )}
                      </div>
                    )}

                    {/* Initial thinking state */}
                    {!msg.content && !msg.done && !msg.error && msg.toolCalls.length === 0 && (
                      <div className="flex items-center gap-2 text-xs text-zinc-500 mt-1">
                        <Loader2 size={13} className="animate-spin" />
                        Pensando…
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
          <div className="flex gap-2 bg-zinc-900 border border-zinc-800 rounded-2xl p-2 focus-within:border-zinc-600 transition-colors">
            <textarea
              ref={inputRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={streaming}
              placeholder="Escribe tu pregunta… (Enter para enviar, Shift+Enter para nueva línea)"
              rows={1}
              className="flex-1 bg-transparent resize-none text-sm text-zinc-100 placeholder-zinc-600 focus:outline-none px-2 py-1.5 max-h-32"
              style={{ fieldSizing: "content" } as React.CSSProperties}
            />
            <button
              onClick={sendMessage}
              disabled={!input.trim() || streaming}
              className="flex-shrink-0 bg-blue-600 hover:bg-blue-500 disabled:opacity-40 disabled:cursor-not-allowed text-white rounded-xl px-3 py-2 transition-colors self-end"
            >
              <Send size={16} />
            </button>
          </div>
          <p className="text-xs text-zinc-700 mt-1 text-center">El agente puede buscar múltiples veces si lo necesita</p>
        </div>
      </div>

      {/* ── Right: page preview panel ── */}
      {pinned && (
        <div className="flex-[2] min-w-0 ml-4">
          <PagePanel
            pinned={pinned}
            onClose={() => setPinned(null)}
            onOpenLightbox={() => setLightboxOpen(true)}
          />
        </div>
      )}

      {/* Lightbox (full screen with heatmap) */}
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
