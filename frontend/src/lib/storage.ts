"use client";

import { useCallback, useEffect, useState } from "react";
import type { ExperimentConfig, ExperimentRunResult, EvalQuestion, EvalRunResponse } from "./api";

// ------------------------------------------------------------------ //
// Generic localStorage-backed state                                   //
// ------------------------------------------------------------------ //

export function useLocalStorage<T>(key: string, initial: T) {
  const [value, setValue] = useState<T>(initial);
  const [hydrated, setHydrated] = useState(false);

  useEffect(() => {
    try {
      const raw = localStorage.getItem(key);
      if (raw != null) setValue(JSON.parse(raw) as T);
    } catch {
      /* ignore */
    }
    setHydrated(true);
  }, [key]);

  const update = useCallback(
    (next: T | ((prev: T) => T)) => {
      setValue((prev) => {
        const resolved =
          typeof next === "function" ? (next as (p: T) => T)(prev) : next;
        try {
          localStorage.setItem(key, JSON.stringify(resolved));
        } catch {
          /* ignore quota */
        }
        return resolved;
      });
    },
    [key]
  );

  return [value, update, hydrated] as const;
}

function uid(): string {
  return Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
}

// ------------------------------------------------------------------ //
// Datasets — named lists of evaluation queries                        //
// ------------------------------------------------------------------ //

export interface Dataset {
  id: string;
  name: string;
  queries: string[];
  createdAt: number;
}

const DATASETS_KEY = "docqa.datasets.v1";

export function useDatasets() {
  const [datasets, setDatasets, hydrated] = useLocalStorage<Dataset[]>(DATASETS_KEY, []);

  const create = useCallback(
    (name: string, queries: string[] = []) => {
      const ds: Dataset = { id: uid(), name, queries, createdAt: Date.now() };
      setDatasets((prev) => [ds, ...prev]);
      return ds;
    },
    [setDatasets]
  );

  const update = useCallback(
    (id: string, patch: Partial<Dataset>) =>
      setDatasets((prev) => prev.map((d) => (d.id === id ? { ...d, ...patch } : d))),
    [setDatasets]
  );

  const remove = useCallback(
    (id: string) => setDatasets((prev) => prev.filter((d) => d.id !== id)),
    [setDatasets]
  );

  return { datasets, hydrated, create, update, remove };
}

// ------------------------------------------------------------------ //
// Eval datasets — labelled questions (with ground truth)              //
// ------------------------------------------------------------------ //

export interface EvalDataset {
  id: string;
  name: string;
  items: EvalQuestion[];
  createdAt: number;
}

const EVAL_DATASETS_KEY = "docqa.evalDatasets.v1";

export function useEvalDatasets() {
  const [datasets, setDatasets, hydrated] = useLocalStorage<EvalDataset[]>(EVAL_DATASETS_KEY, []);

  const create = useCallback(
    (name: string, items: EvalQuestion[] = []) => {
      const ds: EvalDataset = { id: uid(), name, items, createdAt: Date.now() };
      setDatasets((prev) => [ds, ...prev]);
      return ds;
    },
    [setDatasets]
  );

  const update = useCallback(
    (id: string, patch: Partial<EvalDataset>) =>
      setDatasets((prev) => prev.map((d) => (d.id === id ? { ...d, ...patch } : d))),
    [setDatasets]
  );

  const remove = useCallback(
    (id: string) => setDatasets((prev) => prev.filter((d) => d.id !== id)),
    [setDatasets]
  );

  return { datasets, hydrated, create, update, remove };
}

// ------------------------------------------------------------------ //
// Benchmark runs — saved experiment results                           //
// ------------------------------------------------------------------ //

export interface SavedBenchmarkRun {
  id: string;
  name: string;
  createdAt: number;
  k: number;
  configs: ExperimentConfig[];
  queries: string[];
  // per query → per config run result
  matrix: { query: string; runs: ExperimentRunResult[] }[];
}

const RUNS_KEY = "docqa.benchmarkRuns.v1";

export function useBenchmarkRuns() {
  const [runs, setRuns, hydrated] = useLocalStorage<SavedBenchmarkRun[]>(RUNS_KEY, []);

  const save = useCallback(
    (run: Omit<SavedBenchmarkRun, "id" | "createdAt">) => {
      const full: SavedBenchmarkRun = { ...run, id: uid(), createdAt: Date.now() };
      setRuns((prev) => [full, ...prev].slice(0, 50));
      return full;
    },
    [setRuns]
  );

  const remove = useCallback(
    (id: string) => setRuns((prev) => prev.filter((r) => r.id !== id)),
    [setRuns]
  );

  return { runs, hydrated, save, remove };
}

// ------------------------------------------------------------------ //
// Eval runs — saved golden-set evaluations                            //
// ------------------------------------------------------------------ //

export interface SavedEvalRun {
  id: string;
  name: string;
  createdAt: number;
  datasetName: string;
  response: EvalRunResponse;
}

const EVAL_RUNS_KEY = "docqa.evalRuns.v1";

export function useEvalRuns() {
  const [runs, setRuns, hydrated] = useLocalStorage<SavedEvalRun[]>(EVAL_RUNS_KEY, []);

  const save = useCallback(
    (run: Omit<SavedEvalRun, "id" | "createdAt">) => {
      const full: SavedEvalRun = { ...run, id: uid(), createdAt: Date.now() };
      setRuns((prev) => [full, ...prev].slice(0, 30));
      return full;
    },
    [setRuns]
  );

  const remove = useCallback(
    (id: string) => setRuns((prev) => prev.filter((r) => r.id !== id)),
    [setRuns]
  );

  return { runs, hydrated, save, remove };
}

// ------------------------------------------------------------------ //
// Chat sessions                                                       //
// ------------------------------------------------------------------ //

export interface SavedChatSession {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  historyJson?: string;
  // lightweight transcript for preview/restore
  transcript: { role: "user" | "assistant"; content: string }[];
}

const SESSIONS_KEY = "docqa.chatSessions.v1";

export function useChatSessions() {
  const [sessions, setSessions, hydrated] = useLocalStorage<SavedChatSession[]>(SESSIONS_KEY, []);

  const upsert = useCallback(
    (session: SavedChatSession) =>
      setSessions((prev) => {
        const idx = prev.findIndex((s) => s.id === session.id);
        if (idx === -1) return [session, ...prev].slice(0, 50);
        const next = [...prev];
        next[idx] = session;
        return next;
      }),
    [setSessions]
  );

  const remove = useCallback(
    (id: string) => setSessions((prev) => prev.filter((s) => s.id !== id)),
    [setSessions]
  );

  return { sessions, hydrated, upsert, remove, newId: uid };
}
