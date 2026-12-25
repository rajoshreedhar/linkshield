import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import type { Verdict } from "@/types/scan";

type BadgeTone = "neutral" | "accent" | "safe" | "suspicious" | "high_risk";

interface BadgeProps {
  children: ReactNode;
  tone?: BadgeTone;
  className?: string;
}

const TONE_CLASSES: Record<BadgeTone, string> = {
  neutral: "bg-surface-elevated text-text-secondary border-border-default",
  accent: "bg-surface-elevated text-accent border-accent/40",
  safe: "bg-safe-bg text-safe-text border-safe-border",
  suspicious: "bg-suspicious-bg text-suspicious-text border-suspicious-border",
  high_risk: "bg-high-bg text-high-text border-high-border",
};

export function verdictToTone(verdict: Verdict): BadgeTone {
  if (verdict === "Safe") return "safe";
  if (verdict === "Suspicious") return "suspicious";
  return "high_risk";
}

export function Badge({ children, tone = "neutral", className }: BadgeProps) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono text-[11px] font-medium tracking-wider uppercase",
        TONE_CLASSES[tone],
        className,
      )}
    >
      {children}
    </span>
  );
}
