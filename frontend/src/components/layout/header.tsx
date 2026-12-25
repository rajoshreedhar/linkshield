import { Shield } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import type { HealthResponse } from "@/types/scan";

interface HeaderProps {
  health: HealthResponse | null;
}

export function Header({ health }: HeaderProps) {
  const isOnline = health?.status === "healthy" && health.model_loaded;
  const statusLabel = health === null ? "CHECKING" : isOnline ? "ONLINE" : "OFFLINE";

  return (
    <header className="w-full border-b border-border-subtle bg-surface/90">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6 lg:px-8">
        <div className="flex min-w-0 items-center gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-border-default bg-surface-elevated text-accent">
            <Shield className="h-5 w-5" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <h1 className="text-base font-semibold tracking-wide text-text-primary sm:text-lg">
              LINKSHIELD
            </h1>
            <p className="font-mono text-[11px] tracking-wider text-text-muted uppercase">
              ZERO-HOUR PHISHING TRIAGE
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <Badge tone={isOnline ? "safe" : health === null ? "neutral" : "high_risk"}>
            <span
              className={`h-2 w-2 rounded-full ${
                isOnline ? "bg-safe-text" : health === null ? "bg-text-muted" : "bg-high-text"
              }`}
              aria-hidden="true"
            />
            SYSTEM STATUS: {statusLabel}
          </Badge>
        </div>
      </div>
    </header>
  );
}
