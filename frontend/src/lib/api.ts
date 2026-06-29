const BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export interface SearchResult {
  doc_id: string;
  filename: string;
  page_num: number;
  score: number;
  metadata: Record<string, unknown>;
}

export interface SearchParams {
  q: string;
  k?: number;
  oversample?: number;
  use_reranker?: boolean;
  use_router?: boolean;
  use_context_exp?: boolean;
}

export interface Document {
  doc_id: string;
  filename: string;
  page_count: number;
}

export interface IngestStep {
  name: string;
  status: "running" | "done";
  elapsed_s: number;
  detail?: string | null;
}

export interface Job {
  job_id: string;
  status: "queued" | "running" | "done" | "failed";
  created_at: string;
  finished_at?: string;
  result?: {
    files: { pdf_path: string; doc_id: string; pages_ingested: number; error?: string }[];
    total_pages: number;
    duration_s: number;
    has_errors: boolean;
  };
  error?: string;
  steps?: IngestStep[];
}

export async function search(params: SearchParams): Promise<SearchResult[]> {
  const qs = new URLSearchParams({
    q: params.q,
    k: String(params.k ?? 3),
    oversample: String(params.oversample ?? 10),
    use_reranker: String(params.use_reranker ?? false),
    use_router: String(params.use_router ?? false),
    use_context_exp: String(params.use_context_exp ?? true),
  });
  const res = await fetch(`${BASE}/search?${qs}`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function listDocuments(): Promise<Document[]> {
  const res = await fetch(`${BASE}/documents`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function deleteDocument(docId: string): Promise<void> {
  const res = await fetch(`${BASE}/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await res.text());
}

export async function uploadDocuments(files: File[], structured = false): Promise<Job> {
  const form = new FormData();
  for (const f of files) form.append("files", f);
  const url = `${BASE}/documents/upload?structured=${structured}`;
  const res = await fetch(url, { method: "POST", body: form });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function pollJob(jobId: string): Promise<Job> {
  const res = await fetch(`${BASE}/documents/jobs/${jobId}`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export function pageImageUrl(docId: string, pageNum: number): string {
  return `${BASE}/documents/${encodeURIComponent(docId)}/pages/${pageNum}/image`;
}

export interface HeatmapData {
  scores: number[];
  grid_h: number;
  grid_w: number;
  n_patches: number;
}

// ------------------------------------------------------------------ //
// Chat                                                                 //
// ------------------------------------------------------------------ //

export type ChatSSEEvent =
  | { type: "text"; content: string }
  | { type: "tool_call"; tool: string; args: Record<string, unknown>; call_id?: string }
  | { type: "tool_result"; content: string; call_id?: string; elapsed_s?: number }
  | { type: "done"; history: string; total_s?: number }
  | { type: "error"; detail: string; traceback?: string };

export interface ChatParams {
  message: string;
  history_json?: string;
  skills?: string[];
  use_reranker?: boolean;
  use_context_exp?: boolean;
  k?: number;
}

export interface ChatSkill {
  id: string;
  label: string;
  description: string;
  default_on: boolean;
}

export async function fetchChatSkills(): Promise<ChatSkill[]> {
  const res = await fetch(`${BASE}/chat/skills`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

// ------------------------------------------------------------------ //
// Chat session persistence (durable history incl. tool-call traces)   //
// ------------------------------------------------------------------ //

export interface ChatSessionMeta {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
}

export interface ChatSessionFull extends ChatSessionMeta {
  historyJson?: string;
  transcript: unknown[]; // full Message[] (incl. toolCalls); shape owned by chat UI
}

export async function listChatSessions(): Promise<ChatSessionMeta[]> {
  const res = await fetch(`${BASE}/chat/sessions`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function getChatSession(id: string): Promise<ChatSessionFull> {
  const res = await fetch(`${BASE}/chat/sessions/${encodeURIComponent(id)}`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function putChatSession(session: ChatSessionFull): Promise<void> {
  const res = await fetch(`${BASE}/chat/sessions/${encodeURIComponent(session.id)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(session),
  });
  if (!res.ok) throw new Error(await res.text());
}

export async function deleteChatSession(id: string): Promise<void> {
  const res = await fetch(`${BASE}/chat/sessions/${encodeURIComponent(id)}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await res.text());
}

export async function* streamChat(
  params: ChatParams,
  signal?: AbortSignal
): AsyncGenerator<ChatSSEEvent> {
  const res = await fetch(`${BASE}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(await res.text());

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      if (line.startsWith("data: ")) {
        try { yield JSON.parse(line.slice(6)); } catch {}
      }
    }
  }
}

export async function fetchHeatmap(docId: string, pageNum: number, q: string): Promise<HeatmapData> {
  const url = `${BASE}/documents/${encodeURIComponent(docId)}/pages/${pageNum}/heatmap?q=${encodeURIComponent(q)}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

// ------------------------------------------------------------------ //
// Stats                                                                //
// ------------------------------------------------------------------ //

export interface GpuStats {
  available: boolean;
  name?: string | null;
  vram_used_mb?: number | null;
  vram_total_mb?: number | null;
  vram_reserved_mb?: number | null;
}

export interface Stats {
  doc_count: number;
  page_count: number;
  section_count: number;
  embedder: string;
  reranker: string;
  gpu: GpuStats;
}

export async function getStats(): Promise<Stats> {
  const res = await fetch(`${BASE}/stats`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

// ------------------------------------------------------------------ //
// Experiments (Playground A/B + Benchmark)                            //
// ------------------------------------------------------------------ //

export interface ExperimentConfig {
  label: string;
  use_reranker: boolean;
  use_router: boolean;
  use_context_exp: boolean;
}

export interface ExperimentRunResult {
  label: string;
  config: ExperimentConfig;
  results: SearchResult[];
  timings: Record<string, number>;
  elapsed_ms: number;
  error?: string | null;
}

export interface ExperimentResponse {
  query: string;
  k: number;
  runs: ExperimentRunResult[];
}

export async function runExperiment(params: {
  query: string;
  configs: ExperimentConfig[];
  k?: number;
  oversample?: number;
}): Promise<ExperimentResponse> {
  const res = await fetch(`${BASE}/experiments/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: params.query,
      configs: params.configs,
      k: params.k ?? 5,
      oversample: params.oversample ?? 15,
    }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export const PRESET_CONFIGS: ExperimentConfig[] = [
  { label: "ColQwen2 baseline", use_reranker: false, use_router: false, use_context_exp: false },
  { label: "+ Context Expansion", use_reranker: false, use_router: false, use_context_exp: true },
  { label: "+ Router", use_reranker: false, use_router: true, use_context_exp: true },
  { label: "+ Argus reranker", use_reranker: true, use_router: false, use_context_exp: true },
  { label: "Full pipeline", use_reranker: true, use_router: true, use_context_exp: true },
];

// ------------------------------------------------------------------ //
// Audit pipeline (text/chunk path)                                    //
// ------------------------------------------------------------------ //

export interface AuditDocument {
  doc_id: string;
  filename: string;
  chunk_count: number;
  page_count: number;
  section_count: number;
}

export interface ChunkResult {
  chunk_id: string;
  doc_id: string;
  filename: string;
  page_first: number;
  page_last: number;
  section_path: string;
  score: number;
  text_snippet: string;
  element_types: string[];
  metadata: Record<string, unknown>;
}

export interface AuditSearchResponse {
  query: string;
  results: ChunkResult[];
  timings: Record<string, number>;
}

export interface AuditAnswerResponse {
  query: string;
  answer: string;
  sources: ChunkResult[];
  timings: Record<string, number>;
}

export async function uploadAudit(files: File[]): Promise<Job> {
  const form = new FormData();
  for (const f of files) form.append("files", f);
  const res = await fetch(`${BASE}/audit/upload`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function ingestAudit(pdfPaths: string[], docIds?: string[]): Promise<Job> {
  const res = await fetch(`${BASE}/audit/ingest`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pdf_paths: pdfPaths, doc_ids: docIds ?? null }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function searchAudit(params: {
  query: string;
  k?: number;
  doc_id?: string | null;
  section_path?: string | null;
  use_bm25?: boolean;
}): Promise<AuditSearchResponse> {
  const res = await fetch(`${BASE}/audit/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: params.query,
      k: params.k ?? 8,
      doc_id: params.doc_id ?? null,
      section_path: params.section_path ?? null,
      use_bm25: params.use_bm25 ?? true,
    }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function answerAudit(params: {
  query: string;
  k?: number;
  doc_id?: string | null;
}): Promise<AuditAnswerResponse> {
  const res = await fetch(`${BASE}/audit/answer`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: params.query,
      k: params.k ?? 8,
      doc_id: params.doc_id ?? null,
    }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function listAuditDocuments(): Promise<AuditDocument[]> {
  const res = await fetch(`${BASE}/audit/documents`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function listAuditSections(docId: string): Promise<string[]> {
  const res = await fetch(`${BASE}/audit/documents/${encodeURIComponent(docId)}/sections`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function deleteAuditDocument(docId: string): Promise<void> {
  const res = await fetch(`${BASE}/audit/${encodeURIComponent(docId)}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await res.text());
}

// ------------------------------------------------------------------ //
// Evaluation (golden-set metrics over all retrieval methods)          //
// ------------------------------------------------------------------ //

export const EVAL_METHODS = [
  "dense",
  "bm25",
  "hybrid",
  "hybrid+rerank",
  "visual",
  "visual+argus",
  "get_section",
] as const;
export type EvalMethod = (typeof EVAL_METHODS)[number];

export interface EvalGoldenItem {
  id: string;
  type: string;
  doc_id: string;
  question: string;
  expected_pages: number[];
  expected_answer: string;
  notes?: string | null;
  section?: string | null;
}

export interface EvalQuestion {
  id: string;
  doc_id: string;
  question: string;
  expected_pages: number[];
  type: string;
  section?: string | null;
  expected_answer?: string;
}

export interface EvalRetrievedItem {
  doc_id: string;
  filename: string;
  page: number;
  page_last?: number | null;
  score: number;
  section_path: string;
  text_snippet: string;
  kind: "chunk" | "page" | "section";
  relevant: boolean;
}

export interface EvalMetrics {
  page_hit: number;
  precision: number;
  recall: number;
  mrr: number;
}

export interface EvalMethodResult {
  method: string;
  items: EvalRetrievedItem[];
  metrics: EvalMetrics;
  elapsed_ms: number;
  verdict?: string | null;
  error?: string | null;
}

export interface EvalQuestionResult {
  id: string;
  question: string;
  doc_id: string;
  type: string;
  expected_pages: number[];
  per_method: Record<string, EvalMethodResult>;
}

export interface EvalAggRow {
  page_hit: number;
  precision: number;
  recall: number;
  mrr: number;
  qa?: number | null;
  avg_latency_ms: number;
  n: number;
}

export interface EvalRunResponse {
  k: number;
  methods: string[];
  results: EvalQuestionResult[];
  aggregate: Record<string, EvalAggRow>;
}

export async function fetchGolden(): Promise<EvalGoldenItem[]> {
  const res = await fetch(`${BASE}/eval/golden`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function runEval(params: {
  questions: EvalQuestion[];
  methods: string[];
  k?: number;
  judge?: boolean;
}): Promise<EvalRunResponse> {
  const res = await fetch(`${BASE}/eval/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      questions: params.questions,
      methods: params.methods,
      k: params.k ?? 5,
      judge: params.judge ?? false,
    }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}
