import { ArrowDownRight, ArrowUpRight, Info } from "lucide-react";
import { Tooltip } from "@/components/ui/tooltip";
import { formatFeatureValue } from "@/lib/utils";
import type { Attribution } from "@/types/scan";

interface AttributionBarProps {
  attribution: Attribution;
  maxAbsImpact: number;
}

export function AttributionBar({ attribution, maxAbsImpact }: AttributionBarProps) {
  const isRiskIncreasing = attribution.direction === "risk_increasing";
  const normalizedWidth =
    maxAbsImpact > 0
      ? Math.max(4, Math.min(100, Math.round((Math.abs(attribution.impact) / maxAbsImpact) * 100)))
      : 4;

  const sign = attribution.impact >= 0 ? "+" : "";

  return (
    <div className="min-w-0 space-y-1.5 rounded-lg border border-border-subtle bg-surface-elevated p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5">
          {isRiskIncreasing ? (
            <ArrowUpRight className="h-3.5 w-3.5 shrink-0 text-high-text" aria-hidden="true" />
          ) : (
            <ArrowDownRight className="h-3.5 w-3.5 shrink-0 text-safe-text" aria-hidden="true" />
          )}
          <span className="truncate font-mono text-xs font-medium text-text-primary">
            {attribution.feature}
          </span>
          <Tooltip label={attribution.description}>
            <Info className="h-3.5 w-3.5 shrink-0 text-text-muted" aria-hidden="true" />
          </Tooltip>
        </div>

        <div className="flex shrink-0 items-center gap-2 font-mono text-[11px]">
          <span className="rounded bg-bg-main px-1.5 py-0.5 text-text-secondary">
            val={formatFeatureValue(attribution.value)}
          </span>
          <span className={isRiskIncreasing ? "text-high-text" : "text-safe-text"}>
            {sign}
            {attribution.impact.toFixed(3)}
          </span>
        </div>
      </div>

      <div className="h-1.5 w-full overflow-hidden rounded-full bg-bg-main">
        <div
          className={`h-full rounded-full ${
            isRiskIncreasing ? "bg-high-text" : "bg-safe-text"
          }`}
          style={{ width: `${normalizedWidth}%` }}
        />
      </div>

      <p className="text-xs text-text-secondary">{attribution.description}</p>
    </div>
  );
}
