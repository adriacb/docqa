"use client";

import { type ReactNode, type ButtonHTMLAttributes } from "react";
import { Loader2 } from "lucide-react";

export function cn(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(" ");
}

// ------------------------------------------------------------------ //
// Card                                                                //
// ------------------------------------------------------------------ //

export function Card({
  children,
  className,
  ...rest
}: { children: ReactNode; className?: string } & React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn(
        "rounded-xl border border-line bg-surface",
        className
      )}
      {...rest}
    >
      {children}
    </div>
  );
}

// ------------------------------------------------------------------ //
// Button                                                              //
// ------------------------------------------------------------------ //

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "ghost" | "outline" | "danger";
  size?: "sm" | "md";
  loading?: boolean;
};

export function Button({
  variant = "primary",
  size = "md",
  loading,
  className,
  children,
  disabled,
  ...rest
}: ButtonProps) {
  const base =
    "inline-flex items-center justify-center gap-2 font-medium rounded-lg transition-colors disabled:opacity-45 disabled:cursor-not-allowed focus:outline-none";
  const sizes = { sm: "text-xs px-2.5 py-1.5", md: "text-sm px-4 py-2" };
  const variants = {
    primary: "bg-accent hover:bg-accent-hi text-white shadow-sm shadow-accent/20",
    ghost: "text-muted hover:text-fg hover:bg-surface-2",
    outline: "border border-line-strong text-fg hover:bg-surface-2",
    danger: "bg-danger/15 text-danger hover:bg-danger/25 border border-danger/30",
  };
  return (
    <button
      className={cn(base, sizes[size], variants[variant], className)}
      disabled={disabled || loading}
      {...rest}
    >
      {loading && <Loader2 size={size === "sm" ? 13 : 15} className="animate-spin" />}
      {children}
    </button>
  );
}

// ------------------------------------------------------------------ //
// Toggle                                                              //
// ------------------------------------------------------------------ //

export function Toggle({
  label,
  value,
  onChange,
  hint,
}: {
  label: string;
  value: boolean;
  onChange: (v: boolean) => void;
  hint?: string;
}) {
  return (
    <label className="flex items-center gap-2.5 cursor-pointer select-none group" title={hint}>
      <span
        onClick={() => onChange(!value)}
        className={cn(
          "w-9 h-5 rounded-full relative transition-colors flex-shrink-0",
          value ? "bg-accent" : "bg-surface-3"
        )}
      >
        <span
          className={cn(
            "absolute top-0.5 left-0.5 w-4 h-4 bg-white rounded-full shadow transition-transform",
            value && "translate-x-4"
          )}
        />
      </span>
      <span className={cn("text-sm transition-colors", value ? "text-fg" : "text-muted group-hover:text-fg")}>
        {label}
      </span>
    </label>
  );
}

// ------------------------------------------------------------------ //
// Slider                                                              //
// ------------------------------------------------------------------ //

export function Slider({
  label,
  min,
  max,
  value,
  onChange,
}: {
  label: string;
  min: number;
  max: number;
  value: number;
  onChange: (v: number) => void;
}) {
  return (
    <label className="flex items-center gap-2.5 text-sm">
      <span className="text-muted whitespace-nowrap">{label}</span>
      <input
        type="range"
        min={min}
        max={max}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-24 accent-accent"
        style={{ accentColor: "var(--color-accent)" }}
      />
      <span className="text-fg w-5 text-center tabular-nums">{value}</span>
    </label>
  );
}

// ------------------------------------------------------------------ //
// Badge                                                               //
// ------------------------------------------------------------------ //

export function Badge({
  children,
  tone = "neutral",
  className,
}: {
  children: ReactNode;
  tone?: "neutral" | "accent" | "ok" | "warn" | "danger";
  className?: string;
}) {
  const tones = {
    neutral: "bg-surface-3 text-muted border-line-strong",
    accent: "bg-accent-soft text-accent-hi border-accent/40",
    ok: "bg-ok-soft text-ok border-ok/30",
    warn: "bg-warn/10 text-warn border-warn/30",
    danger: "bg-danger-soft text-danger border-danger/30",
  };
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded-full border",
        tones[tone],
        className
      )}
    >
      {children}
    </span>
  );
}

// ------------------------------------------------------------------ //
// ScorePill — score → color (rojo→verde)                              //
// ------------------------------------------------------------------ //

export function ScorePill({ score, label }: { score: number; label?: string }) {
  // ColQwen2 típico 5-20; normalizamos a 0..1 con 20 como tope
  const pct = Math.min(Math.max(score / 20, 0), 1);
  const hue = Math.round(pct * 130);
  return (
    <span
      className="text-[10px] font-mono px-1.5 py-0.5 rounded-full border tabular-nums whitespace-nowrap"
      style={{
        color: `hsl(${hue},70%,62%)`,
        borderColor: `hsl(${hue},45%,30%)`,
        backgroundColor: `hsl(${hue},40%,9%)`,
      }}
    >
      {label ? `${label} ` : ""}
      {score.toFixed(3)}
    </span>
  );
}

// ------------------------------------------------------------------ //
// Input / Textarea                                                    //
// ------------------------------------------------------------------ //

export function Input(props: React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      {...props}
      className={cn(
        "bg-surface-2 border border-line rounded-lg px-3.5 py-2 text-sm text-fg placeholder-faint",
        "focus:outline-none focus:border-accent/60 focus:ring-1 focus:ring-accent/40 transition-colors",
        props.className
      )}
    />
  );
}

// ------------------------------------------------------------------ //
// Page — scrollable container for standard pages                      //
// ------------------------------------------------------------------ //

export function Page({
  children,
  width = "default",
}: {
  children: ReactNode;
  width?: "default" | "narrow" | "wide" | "full";
}) {
  const widths = {
    narrow: "max-w-2xl",
    default: "max-w-5xl",
    wide: "max-w-7xl",
    full: "max-w-none",
  };
  return (
    <div className="h-full overflow-y-auto bg-grid">
      <div className={cn("mx-auto px-6 py-8", widths[width])}>{children}</div>
    </div>
  );
}

// ------------------------------------------------------------------ //
// Section heading                                                     //
// ------------------------------------------------------------------ //

export function PageHeader({
  title,
  subtitle,
  icon: Icon,
  actions,
}: {
  title: string;
  subtitle?: string;
  icon?: React.ComponentType<{ size?: number; className?: string }>;
  actions?: ReactNode;
}) {
  return (
    <div className="flex items-start justify-between gap-4 mb-6">
      <div className="flex items-start gap-3">
        {Icon && (
          <div className="mt-0.5 rounded-lg bg-accent-soft border border-accent/30 p-2 text-accent-hi">
            <Icon size={18} />
          </div>
        )}
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-fg">{title}</h1>
          {subtitle && <p className="text-sm text-muted mt-0.5">{subtitle}</p>}
        </div>
      </div>
      {actions && <div className="flex items-center gap-2 flex-shrink-0">{actions}</div>}
    </div>
  );
}

// ------------------------------------------------------------------ //
// EmptyState                                                          //
// ------------------------------------------------------------------ //

export function EmptyState({
  icon: Icon,
  title,
  hint,
  children,
}: {
  icon: React.ComponentType<{ size?: number; className?: string }>;
  title: string;
  hint?: string;
  children?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center text-center py-16 px-4 text-faint">
      <Icon size={36} className="opacity-30 mb-3" />
      <p className="text-sm text-muted">{title}</p>
      {hint && <p className="text-xs mt-1">{hint}</p>}
      {children && <div className="mt-4">{children}</div>}
    </div>
  );
}

// ------------------------------------------------------------------ //
// ErrorBanner                                                         //
// ------------------------------------------------------------------ //

export function ErrorBanner({ message }: { message: string }) {
  return (
    <div className="rounded-lg border border-danger/30 bg-danger-soft text-danger px-3.5 py-2.5 text-sm">
      {message}
    </div>
  );
}
