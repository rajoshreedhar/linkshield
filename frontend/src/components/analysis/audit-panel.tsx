"use client";

import { AlertCircle, RefreshCw, ShieldCheck } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { formatScore } from "@/lib/utils";
import type { AuditMetricsResponse } from "@/types/audit";

interface AuditPanelProps {
  audit: AuditMetricsResponse | null;
  loading: boolean;
  error: string | null;
  onRetry: () => Promise<void>;
}

export function AuditPanel({ audit, loading, error, onRetry }: AuditPanelProps) {
  if (loading) {
    return (
      <Card className="col-span-1 space-y-3 md:col-span-6 xl:col-span-12">
        <Skeleton className="h-5 w-60" />
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          <Skeleton className="h-36 w-full" />
          <Skeleton className="h-36 w-full" />
        </div>
      </Card>
    );
  }

  if (error || !audit) {
    return (
      <Card className="col-span-1 space-y-3 md:col-span-6 xl:col-span-12">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-text-primary sm:text-base">
            Shortcut-Leakage Evaluation Audit
          </h2>
          <button
            type="button"
            onClick={() => void onRetry()}
            className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md border border-border-default bg-surface-elevated px-3 py-1.5 font-mono text-xs text-text-primary hover:bg-surface-hover"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            Retry
          </button>
        </div>
        <div className="flex items-start gap-2 rounded-lg border border-high-border bg-high-bg p-3 text-sm text-high-text">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{error || "Audit metrics are currently unavailable."}</span>
        </div>
      </Card>
    );
  }

  return (
    <Card className="col-span-1 space-y-4 md:col-span-6 xl:col-span-12">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="space-y-0.5">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-text-primary sm:text-base">
            <ShieldCheck className="h-4 w-4 text-accent" aria-hidden="true" />
            Shortcut-Leakage Evaluation Audit
          </h2>
          <p className="font-mono text-[11px] text-text-muted">
            REPORTED FROM /audit-metrics &middot; DATASET: {audit.evaluation_dataset} &middot;
            GROUPING: {audit.grouping_column}
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Badge tone="safe">
            GROUPED OVERLAP: {audit.leakage_audit.grouped_split_overlap_count}
          </Badge>
          <Badge tone="suspicious">
            RANDOM OVERLAP: {audit.leakage_audit.random_split_overlap_count}
          </Badge>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <div className="min-w-0 rounded-lg border border-border-subtle bg-surface-elevated p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="font-mono text-xs font-semibold text-suspicious-text uppercase">
              Stratified Random Split (Leakage Demo)
            </span>
            <span className="font-mono text-[11px] text-text-muted">
              {audit.leakage_audit.random_split_overlap_count} shared entities/fold
            </span>
          </div>
          <dl className="mt-3 grid grid-cols-2 gap-3 font-mono text-xs sm:grid-cols-4">
            <div>
              <dt className="text-[11px] text-text-muted">PR-AUC</dt>
              <dd className="mt-0.5 text-text-primary">{formatScore(audit.random_split.pr_auc)}</dd>
            </div>
            <div>
              <dt className="text-[11px] text-text-muted">ROC-AUC</dt>
              <dd className="mt-0.5 text-text-primary">{formatScore(audit.random_split.roc_auc)}</dd>
            </div>
            <div>
              <dt className="text-[11px] text-text-muted">FPR@95%TPR</dt>
              <dd className="mt-0.5 text-text-primary">
                {formatScore(audit.random_split.fpr_at_tpr["0.95"] ?? 0)}
              </dd>
            </div>
            <div>
              <dt className="text-[11px] text-text-muted">FPR@99%TPR</dt>
              <dd className="mt-0.5 text-text-primary">
                {formatScore(audit.random_split.fpr_at_tpr["0.99"] ?? 0)}
              </dd>
            </div>
          </dl>
        </div>

        <div className="min-w-0 rounded-lg border border-safe-border/70 bg-surface-elevated p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="font-mono text-xs font-semibold text-safe-text uppercase">
              Entity-Grouped Split (Unseen Entities)
            </span>
            <span className="font-mono text-[11px] text-safe-text">0 entity overlap</span>
          </div>
          <dl className="mt-3 grid grid-cols-2 gap-3 font-mono text-xs sm:grid-cols-4">
            <div>
              <dt className="text-[11px] text-text-muted">PR-AUC</dt>
              <dd className="mt-0.5 text-text-primary">{formatScore(audit.grouped_split.pr_auc)}</dd>
            </div>
            <div>
              <dt className="text-[11px] text-text-muted">ROC-AUC</dt>
              <dd className="mt-0.5 text-text-primary">{formatScore(audit.grouped_split.roc_auc)}</dd>
            </div>
            <div>
              <dt className="text-[11px] text-text-muted">FPR@95%TPR</dt>
              <dd className="mt-0.5 text-text-primary">
                {formatScore(audit.grouped_split.fpr_at_tpr["0.95"] ?? 0)}
              </dd>
            </div>
            <div>
              <dt className="text-[11px] text-text-muted">FPR@99%TPR</dt>
              <dd className="mt-0.5 text-text-primary">
                {formatScore(audit.grouped_split.fpr_at_tpr["0.99"] ?? 0)}
              </dd>
            </div>
          </dl>
        </div>
      </div>

      <p className="text-xs leading-relaxed text-text-secondary">
        {audit.leakage_audit.interpretation} (Evaluated across{" "}
        <span className="font-mono text-text-primary">
          {audit.training_metadata.dataset_size.toLocaleString()}
        </span>{" "}
        URLs,{" "}
        <span className="font-mono text-text-primary">
          {audit.training_metadata.unique_entities.toLocaleString()}
        </span>{" "}
        unique entities,{" "}
        <span className="font-mono text-text-primary">{audit.training_metadata.fold_count}</span>{" "}
        folds, calibration:{" "}
        <span className="font-mono text-text-primary">
          {audit.training_metadata.calibration_method}
        </span>
        .)
      </p>
    </Card>
  );
}
