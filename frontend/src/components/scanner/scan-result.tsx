import { Cpu } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { formatPercent } from "@/lib/utils";
import type { HealthResponse, ScanResponse } from "@/types/scan";

interface ScanResultProps {
  result: ScanResponse | null;
  health: HealthResponse | null;
  isScanning: boolean;
}

export function ScanResult({ result, health, isScanning }: ScanResultProps) {
  if (isScanning) {
    return (
      <Card className="col-span-1 space-y-3 md:col-span-3 xl:col-span-5">
        <Skeleton className="h-5 w-36" />
        <Skeleton className="h-16 w-full" />
        <Skeleton className="h-24 w-full" />
      </Card>
    );
  }

  return (
    <Card className="col-span-1 space-y-4 md:col-span-3 xl:col-span-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-text-primary sm:text-base">
          <Cpu className="h-4 w-4 text-accent" aria-hidden="true" />
          Model Status &amp; Telemetry
        </h2>
        <Badge tone="neutral">
          v{result?.metadata.model_version ?? health?.model_version ?? "1.0.0"}
        </Badge>
      </div>

      {result ? (
        <>
          <div className="grid grid-cols-3 gap-2">
            <div className="min-w-0 rounded-lg border border-border-subtle bg-surface-elevated p-2.5">
              <div className="font-mono text-[11px] text-text-muted uppercase">LightGBM</div>
              <div className="mt-1 font-mono text-sm font-semibold text-text-primary">
                {formatPercent(result.model_scores.lightgbm, 1)}
              </div>
            </div>
            <div className="min-w-0 rounded-lg border border-border-subtle bg-surface-elevated p-2.5">
              <div className="font-mono text-[11px] text-text-muted uppercase">Char CNN</div>
              <div className="mt-1 font-mono text-sm font-semibold text-text-primary">
                {formatPercent(result.model_scores.cnn, 1)}
              </div>
            </div>
            <div className="min-w-0 rounded-lg border border-border-subtle bg-surface-elevated p-2.5">
              <div className="font-mono text-[11px] text-text-muted uppercase">Ensemble</div>
              <div className="mt-1 font-mono text-sm font-semibold text-accent">
                {formatPercent(result.model_scores.ensemble, 1)}
              </div>
            </div>
          </div>

          <dl className="grid grid-cols-2 gap-x-4 gap-y-2 border-t border-border-subtle pt-3 text-xs">
            <div className="min-w-0">
              <dt className="font-mono text-[11px] text-text-muted uppercase">Effective Entity</dt>
              <dd className="mt-0.5 truncate font-mono text-text-primary">
                {result.features.effective_entity}
              </dd>
            </div>
            <div className="min-w-0">
              <dt className="font-mono text-[11px] text-text-muted uppercase">Subdomains / Len</dt>
              <dd className="mt-0.5 font-mono text-text-primary">
                {result.features.subdomain_count} / {result.features.url_length}
              </dd>
            </div>
            <div className="min-w-0">
              <dt className="font-mono text-[11px] text-text-muted uppercase">Domain Entropy</dt>
              <dd className="mt-0.5 font-mono text-text-primary">
                {result.features.domain_entropy.toFixed(2)}
              </dd>
            </div>
            <div className="min-w-0">
              <dt className="font-mono text-[11px] text-text-muted uppercase">Path Entropy</dt>
              <dd className="mt-0.5 font-mono text-text-primary">
                {result.features.path_entropy.toFixed(2)}
              </dd>
            </div>
          </dl>

          <div className="flex flex-wrap gap-1.5 pt-1">
            {result.features.has_userinfo && <Badge tone="high_risk">Userinfo @</Badge>}
            {result.features.has_ip_host && <Badge tone="high_risk">IP Host</Badge>}
            {result.features.has_punycode && <Badge tone="suspicious">Punycode</Badge>}
            {result.features.is_shortener && <Badge tone="suspicious">Shortener</Badge>}
            {result.features.shared_hosting_indicator && (
              <Badge tone="neutral">Shared Host</Badge>
            )}
          </div>
        </>
      ) : (
        <div className="space-y-2 text-xs text-text-secondary">
          <p>
            Calibrated ensemble combines structured lexical trees (LightGBM) with a CPU
            ONNX character-level 1D-CNN.
          </p>
          <p className="font-mono text-[11px] text-text-muted">
            FEATURE SCHEMA: v1.0.0 &middot; ONNX RUNTIME CPU
          </p>
        </div>
      )}
    </Card>
  );
}
