import { BarChart3 } from "lucide-react";
import { AttributionBar } from "@/components/analysis/attribution-bar";
import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import type { Attribution } from "@/types/scan";

interface AttributionPanelProps {
  attributions: Attribution[] | null;
  isScanning: boolean;
}

export function AttributionPanel({ attributions, isScanning }: AttributionPanelProps) {
  if (isScanning) {
    return (
      <Card className="col-span-1 space-y-3 md:col-span-6 xl:col-span-7">
        <Skeleton className="h-5 w-52" />
        <Skeleton className="h-16 w-full" />
        <Skeleton className="h-16 w-full" />
        <Skeleton className="h-16 w-full" />
      </Card>
    );
  }

  const items = attributions ?? [];
  const maxAbsImpact = items.reduce((acc, item) => Math.max(acc, Math.abs(item.impact)), 0);

  return (
    <Card className="col-span-1 space-y-4 md:col-span-6 xl:col-span-7">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-text-primary sm:text-base">
          <BarChart3 className="h-4 w-4 text-accent" aria-hidden="true" />
          LightGBM Feature Attribution
        </h2>
        <span className="font-mono text-[11px] text-text-muted uppercase">
          TreeSHAP log-odds impact
        </span>
      </div>

      {items.length > 0 ? (
        <div className="space-y-2.5">
          {items.map((attr) => (
            <AttributionBar
              key={attr.feature}
              attribution={attr}
              maxAbsImpact={maxAbsImpact}
            />
          ))}
        </div>
      ) : (
        <p className="text-sm text-text-secondary">
          Run a scan to inspect the top lexical features driving the LightGBM component score.
          TreeSHAP explains the LightGBM model specifically, not the character CNN branch.
        </p>
      )}
    </Card>
  );
}
