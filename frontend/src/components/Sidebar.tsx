"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import {
  MessageSquare,
  FlaskConical,
  BarChart3,
  BookOpen,
  Upload,
  Cpu,
  HardDrive,
  Layers,
  ScanSearch,
  PanelLeftClose,
  PanelLeftOpen,
  Circle,
} from "lucide-react";
import { getStats, type Stats } from "@/lib/api";
import { cn } from "@/components/ui";

const GROUPS: {
  label: string;
  links: { href: string; label: string; icon: React.ComponentType<{ size?: number; className?: string }> }[];
}[] = [
  {
    label: "Trabajo",
    links: [
      { href: "/chat", label: "Chat", icon: MessageSquare },
      { href: "/audit", label: "Auditoría", icon: ScanSearch },
      { href: "/playground", label: "Playground", icon: FlaskConical },
    ],
  },
  {
    label: "Experimentos",
    links: [{ href: "/benchmark", label: "Benchmark", icon: BarChart3 }],
  },
  {
    label: "Datos",
    links: [
      { href: "/documents", label: "Documentos", icon: BookOpen },
      { href: "/ingest", label: "Ingesta", icon: Upload },
    ],
  },
];

export default function Sidebar() {
  const pathname = usePathname();
  const [collapsed, setCollapsed] = useState(false);
  const [stats, setStats] = useState<Stats | null>(null);
  const [online, setOnline] = useState<boolean | null>(null);

  useEffect(() => {
    let alive = true;
    async function tick() {
      try {
        const s = await getStats();
        if (!alive) return;
        setStats(s);
        setOnline(true);
      } catch {
        if (!alive) return;
        setOnline(false);
      }
    }
    tick();
    const id = setInterval(tick, 5000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);

  return (
    <aside
      className={cn(
        "flex flex-col h-screen border-r border-line bg-surface flex-shrink-0 transition-all duration-200",
        collapsed ? "w-[60px]" : "w-60"
      )}
    >
      {/* Logo */}
      <div className="flex items-center gap-2.5 h-14 px-3.5 border-b border-line flex-shrink-0">
        <div className="rounded-lg bg-accent p-1.5 text-white flex-shrink-0 shadow-sm shadow-accent/30">
          <Layers size={16} />
        </div>
        {!collapsed && (
          <div className="min-w-0">
            <p className="font-semibold text-fg text-sm leading-tight">DocQA</p>
            <p className="text-[10px] text-faint leading-tight">Multimodal RAG lab</p>
          </div>
        )}
        <button
          onClick={() => setCollapsed((v) => !v)}
          className="ml-auto text-faint hover:text-fg transition-colors"
          title={collapsed ? "Expandir" : "Colapsar"}
        >
          {collapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}
        </button>
      </div>

      {/* Nav */}
      <nav className="flex-1 overflow-y-auto py-3 px-2.5 space-y-5">
        {GROUPS.map((group) => (
          <div key={group.label}>
            {!collapsed && (
              <p className="text-[10px] font-medium uppercase tracking-wider text-faint px-2 mb-1.5">
                {group.label}
              </p>
            )}
            <div className="space-y-0.5">
              {group.links.map(({ href, label, icon: Icon }) => {
                const active = pathname === href;
                return (
                  <Link
                    key={href}
                    href={href}
                    title={collapsed ? label : undefined}
                    className={cn(
                      "flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm transition-colors relative",
                      active
                        ? "bg-accent-soft text-accent-hi font-medium"
                        : "text-muted hover:text-fg hover:bg-surface-2",
                      collapsed && "justify-center"
                    )}
                  >
                    {active && (
                      <span className="absolute left-0 top-1.5 bottom-1.5 w-0.5 rounded-full bg-accent" />
                    )}
                    <Icon size={16} className="flex-shrink-0" />
                    {!collapsed && label}
                  </Link>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      {/* Live status */}
      <StatusWidget stats={stats} online={online} collapsed={collapsed} />
    </aside>
  );
}

function StatusWidget({
  stats,
  online,
  collapsed,
}: {
  stats: Stats | null;
  online: boolean | null;
  collapsed: boolean;
}) {
  const gpu = stats?.gpu;
  const vramPct =
    gpu?.vram_reserved_mb && gpu?.vram_total_mb
      ? Math.min((gpu.vram_reserved_mb / gpu.vram_total_mb) * 100, 100)
      : 0;

  if (collapsed) {
    return (
      <div className="border-t border-line p-3 flex justify-center">
        <Circle
          size={9}
          className={
            online === null ? "text-faint" : online ? "text-ok fill-ok" : "text-danger fill-danger"
          }
        />
      </div>
    );
  }

  return (
    <div className="border-t border-line p-3 space-y-2.5 text-xs">
      <div className="flex items-center gap-1.5">
        <Circle
          size={8}
          className={
            online === null ? "text-faint" : online ? "text-ok fill-ok" : "text-danger fill-danger"
          }
        />
        <span className="text-muted">
          {online === null ? "Conectando…" : online ? "API conectada" : "API offline"}
        </span>
      </div>

      {stats && (
        <>
          <div className="grid grid-cols-3 gap-1.5">
            <Metric icon={BookOpen} value={stats.doc_count} label="docs" />
            <Metric icon={Layers} value={stats.page_count} label="págs" />
            <Metric icon={HardDrive} value={stats.section_count} label="secs" />
          </div>

          <div>
            <div className="flex items-center gap-1.5 text-muted mb-1">
              <Cpu size={11} />
              <span className="truncate">
                {gpu?.available ? gpu.name?.replace(/NVIDIA\s*/i, "") ?? "GPU" : "CPU only"}
              </span>
            </div>
            {gpu?.available && gpu.vram_total_mb && (
              <>
                <div className="h-1.5 rounded-full bg-surface-3 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-accent transition-all"
                    style={{ width: `${vramPct}%` }}
                  />
                </div>
                <p className="text-[10px] text-faint mt-1 tabular-nums">
                  {(gpu.vram_reserved_mb! / 1024).toFixed(1)} /{" "}
                  {(gpu.vram_total_mb / 1024).toFixed(1)} GB VRAM
                </p>
              </>
            )}
          </div>
        </>
      )}
    </div>
  );
}

function Metric({
  icon: Icon,
  value,
  label,
}: {
  icon: React.ComponentType<{ size?: number; className?: string }>;
  value: number;
  label: string;
}) {
  return (
    <div className="rounded-lg bg-surface-2 border border-line px-1.5 py-1.5 flex flex-col items-center">
      <Icon size={11} className="text-faint mb-0.5" />
      <span className="text-fg font-semibold tabular-nums leading-none">{value}</span>
      <span className="text-[9px] text-faint mt-0.5">{label}</span>
    </div>
  );
}
