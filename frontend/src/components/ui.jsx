import React from "react";

export const riskColor = (level) =>
  ({ critical: "text-soc-red", high: "text-soc-amber", medium: "text-soc-cyan", low: "text-soc-green" }[level] ||
  "text-soc-dim");

export const riskBg = (level) =>
  ({
    critical: "bg-soc-red/10 border-soc-red/40",
    high: "bg-soc-amber/10 border-soc-amber/40",
    medium: "bg-soc-cyan/10 border-soc-cyan/40",
    low: "bg-soc-green/10 border-soc-green/40",
  }[level] || "bg-soc-panel2 border-soc-border");

export function Panel({ title, right, children, className = "" }) {
  return (
    <div className={`rounded-lg border border-soc-border bg-soc-panel ${className}`}>
      <div className="flex items-center justify-between px-4 py-2.5 border-b border-soc-border">
        <h3 className="text-[13px] font-semibold tracking-wide text-soc-dim uppercase">{title}</h3>
        {right}
      </div>
      <div className="p-3">{children}</div>
    </div>
  );
}

export function RiskBadge({ level }) {
  return (
    <span className={`px-2 py-0.5 rounded text-[11px] font-semibold border ${riskBg(level)} ${riskColor(level)}`}>
      {String(level).toUpperCase()}
    </span>
  );
}

export function ScoreBar({ value, max = 100, tone = "cyan" }) {
  const pct = Math.max(2, Math.min(100, (value / max) * 100));
  const color = tone === "red" ? "bg-soc-red" : tone === "amber" ? "bg-soc-amber" : "bg-soc-cyan";
  return (
    <div className="h-1.5 w-full rounded bg-soc-border/50 overflow-hidden">
      <div className={`h-full ${color}`} style={{ width: `${pct}%` }} />
    </div>
  );
}

export function Empty({ text }) {
  return <div className="py-8 text-center text-sm text-soc-dim">{text}</div>;
}

export function Btn({ children, onClick, tone = "default", disabled, className = "" }) {
  const tones = {
    default: "border-soc-border hover:border-soc-cyan hover:text-soc-cyan",
    danger: "border-soc-red/50 text-soc-red hover:bg-soc-red/10",
    success: "border-soc-green/50 text-soc-green hover:bg-soc-green/10",
    warn: "border-soc-amber/50 text-soc-amber hover:bg-soc-amber/10",
  };
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      className={`px-3 py-1.5 rounded text-xs font-medium border transition-colors disabled:opacity-40 ${tones[tone]} ${className}`}
    >
      {children}
    </button>
  );
}
