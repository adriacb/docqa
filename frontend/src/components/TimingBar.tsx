"use client";

const STAGES: { key: string; label: string; color: string }[] = [
  { key: "router_ms", label: "Router", color: "#a78bfa" },
  { key: "embed_ms", label: "Embed", color: "#7c6cff" },
  { key: "search_ms", label: "MaxSim", color: "#38bdf8" },
  { key: "expand_ms", label: "Expand", color: "#34d399" },
  { key: "rerank_ms", label: "Argus", color: "#fbbf24" },
];

export function TimingBar({
  timings,
  total,
  compact = false,
}: {
  timings: Record<string, number>;
  total?: number;
  compact?: boolean;
}) {
  const present = STAGES.filter((s) => (timings[s.key] ?? 0) > 0);
  const sum = present.reduce((a, s) => a + (timings[s.key] ?? 0), 0);
  const totalMs = total ?? sum;

  if (sum === 0) {
    return <p className="text-[11px] text-faint">{totalMs.toFixed(0)} ms</p>;
  }

  return (
    <div className="space-y-1.5">
      <div className="flex h-2 rounded-full overflow-hidden bg-surface-3">
        {present.map((s) => (
          <div
            key={s.key}
            title={`${s.label}: ${timings[s.key].toFixed(0)} ms`}
            style={{ width: `${(timings[s.key] / sum) * 100}%`, backgroundColor: s.color }}
          />
        ))}
      </div>
      {!compact && (
        <div className="flex flex-wrap gap-x-3 gap-y-0.5">
          {present.map((s) => (
            <span key={s.key} className="inline-flex items-center gap-1 text-[10px] text-muted">
              <span className="w-2 h-2 rounded-full" style={{ backgroundColor: s.color }} />
              {s.label} <span className="text-faint tabular-nums">{timings[s.key].toFixed(0)}ms</span>
            </span>
          ))}
          <span className="ml-auto text-[10px] text-fg font-medium tabular-nums">
            {totalMs.toFixed(0)} ms
          </span>
        </div>
      )}
    </div>
  );
}
