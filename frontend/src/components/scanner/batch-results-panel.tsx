"use client";

import { ListFilter } from "lucide-react";
import { Badge, verdictToTone } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { formatPercent } from "@/lib/utils";
import type { ScanResponse, ScanTextResponse } from "@/types/scan";

interface BatchResultsPanelProps {
  batch: ScanTextResponse;
  selectedScanId: string | null;
  onSelect: (item: ScanResponse) => void;
}

export function BatchResultsPanel({
  batch,
  selectedScanId,
  onSelect,
}: BatchResultsPanelProps) {
  if (batch.results.length === 0) return null;

  return (
    <Card className="col-span-1 space-y-3 md:col-span-6 xl:col-span-12">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="space-y-0.5">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-text-primary sm:text-base">
            <ListFilter className="h-4 w-4 text-accent" aria-hidden="true" />
            Extracted URLs Triage ({batch.scanned_count})
          </h2>
          <p className="font-mono text-[11px] text-text-muted">
            SORTED BY RISK PROBABILITY &middot; CLICK ANY LINK TO INSPECT SHAP &amp; EXPLANATION
            &middot; {batch.latency_ms.toFixed(1)} ms
          </p>
        </div>

        <div className="flex flex-wrap gap-1.5">
          <Badge tone="high_risk">High Risk: {batch.summary_counts["High Risk"] ?? 0}</Badge>
          <Badge tone="suspicious">Suspicious: {batch.summary_counts["Suspicious"] ?? 0}</Badge>
          <Badge tone="safe">Safe: {batch.summary_counts["Safe"] ?? 0}</Badge>
        </div>
      </div>

      <div className="divide-y divide-border-subtle rounded-lg border border-border-subtle bg-bg-main">
        {batch.results.map((item) => {
          const isSelected = item.scan_id === selectedScanId;
          return (
            <button
              key={item.scan_id}
              type="button"
              onClick={() => onSelect(item)}
              className={`flex min-h-[48px] w-full flex-col items-start justify-between gap-2 px-3.5 py-2.5 text-left transition-colors sm:flex-row sm:items-center ${
                isSelected ? "bg-surface-hover" : "hover:bg-surface-elevated"
              }`}
            >
              <div className="min-w-0 flex-1">
                <p className="break-all font-mono text-xs text-text-primary">
                  {item.submitted_url}
                </p>
                <p className="mt-0.5 font-mono text-[11px] text-text-muted">
                  entity: {item.features.effective_entity}
                </p>
              </div>
              <div className="flex shrink-0 items-center gap-2.5">
                <span className="font-mono text-xs font-semibold text-text-primary">
                  {formatPercent(item.risk_probability, 1)}
                </span>
                <Badge tone={verdictToTone(item.verdict)}>{item.verdict}</Badge>
              </div>
            </button>
          );
        })}
      </div>
    </Card>
  );
}
