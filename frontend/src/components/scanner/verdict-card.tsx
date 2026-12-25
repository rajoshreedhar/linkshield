import { AlertTriangle, CheckCircle2, ShieldAlert } from "lucide-react";
import { Badge, verdictToTone } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { formatPercent } from "@/lib/utils";
import type { ScanResponse, Verdict } from "@/types/scan";

interface VerdictCardProps {
  result: ScanResponse | null;
  isScanning: boolean;
}

const VERDICT_SUMMARY: Record<Verdict, string> = {
  Safe: "Lexical features stay below the suspicious risk threshold. Still verify unexpected senders independently.",
  Suspicious:
    "Lexical structure shows elevated risk indicators. This is not proof of phishing, but caution is advised.",
  "High Risk":
    "Lexical structure contains multiple strong risk indicators. Avoid entering credentials unless independently verified.",
};

const BAR_COLOR: Record<Verdict, string> = {
  Safe: "bg-safe-text",
  Suspicious: "bg-suspicious-text",
  "High Risk": "bg-high-text",
};

function VerdictIcon({ verdict }: { verdict: Verdict }) {
  if (verdict === "Safe") {
    return <CheckCircle2 className="h-4 w-4 text-safe-text" aria-hidden="true" />;
  }
  if (verdict === "Suspicious") {
    return <AlertTriangle className="h-4 w-4 text-suspicious-text" aria-hidden="true" />;
  }
  return <ShieldAlert className="h-4 w-4 text-high-text" aria-hidden="true" />;
}

export function VerdictCard({ result, isScanning }: VerdictCardProps) {
  if (isScanning) {
    return (
      <Card className="col-span-1 space-y-4 md:col-span-3 xl:col-span-7">
        <Skeleton className="h-5 w-32" />
        <Skeleton className="h-10 w-40" />
        <Skeleton className="h-2.5 w-full" />
        <Skeleton className="h-12 w-full" />
      </Card>
    );
  }

  if (!result) {
    return (
      <Card className="col-span-1 flex flex-col justify-between md:col-span-3 xl:col-span-7">
        <div className="space-y-2">
          <h2 className="text-sm font-semibold text-text-primary sm:text-base">
            Risk Verdict
          </h2>
          <p className="text-sm text-text-secondary">
            Submit a URL above to run calibrated LightGBM and Character 1D-CNN lexical triage.
          </p>
        </div>
        <p className="mt-4 font-mono text-[11px] text-text-muted">
          AWAITING INPUT — NO TARGET REQUESTS WILL BE MADE
        </p>
      </Card>
    );
  }

  const pctWidth = `${Math.round(Math.min(Math.max(result.risk_probability, 0), 1) * 100)}%`;

  return (
    <Card className="col-span-1 space-y-4 md:col-span-3 xl:col-span-7">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold text-text-primary sm:text-base">
          Risk Verdict
        </h2>
        <Badge tone={verdictToTone(result.verdict)}>
          <VerdictIcon verdict={result.verdict} />
          {result.verdict}
        </Badge>
      </div>

      <div className="flex flex-wrap items-baseline justify-between gap-3">
        <div className="font-mono text-3xl font-semibold tracking-tight text-text-primary sm:text-4xl">
          {formatPercent(result.risk_probability, 1)}
        </div>
        <div className="flex flex-wrap gap-3 font-mono text-[11px] text-text-secondary uppercase">
          <span>MODEL CONFIDENCE: {result.confidence_label}</span>
          <span>INFERENCE: {result.latency_ms.toFixed(1)} ms</span>
        </div>
      </div>

      <div className="space-y-1.5">
        <div
          className="h-2 w-full overflow-hidden rounded-full bg-surface-elevated"
          role="progressbar"
          aria-valuenow={Math.round(result.risk_probability * 100)}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label="Calibrated ensemble risk probability"
        >
          <div
            className={`h-full rounded-full transition-all ${BAR_COLOR[result.verdict]}`}
            style={{ width: pctWidth }}
          />
        </div>
        <div className="flex justify-between font-mono text-[11px] text-text-muted">
          <span>SUSPICIOUS &ge; {formatPercent(result.thresholds.suspicious, 1)}</span>
          <span>HIGH RISK &ge; {formatPercent(result.thresholds.high_risk, 1)}</span>
        </div>
      </div>

      <p className="text-sm text-text-secondary">{VERDICT_SUMMARY[result.verdict]}</p>

      <div className="rounded-lg border border-border-subtle bg-bg-main px-3 py-2">
        <div className="font-mono text-[11px] text-text-muted uppercase">Submitted URL</div>
        <p className="mt-0.5 break-all font-mono text-xs text-text-primary">
          {result.submitted_url}
        </p>
      </div>
    </Card>
  );
}
