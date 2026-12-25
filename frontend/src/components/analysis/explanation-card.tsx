import { MessageSquareText, ShieldCheck } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import type { Explanation, Verdict } from "@/types/scan";

interface ExplanationCardProps {
  explanation: Explanation | null;
  verdict: Verdict | null;
  isScanning: boolean;
}

export function ExplanationCard({
  explanation,
  verdict,
  isScanning,
}: ExplanationCardProps) {
  if (isScanning) {
    return (
      <Card className="col-span-1 space-y-3 md:col-span-6 xl:col-span-5">
        <Skeleton className="h-5 w-44" />
        <Skeleton className="h-24 w-full" />
        <Skeleton className="h-14 w-full" />
      </Card>
    );
  }

  const badgeLabel =
    explanation?.status === "generated"
      ? "AI-GENERATED EXPLANATION"
      : explanation?.status === "fallback"
        ? "RULE-BASED EXPLANATION"
        : explanation?.status === "not_required"
          ? "LLM GATE: NOT INVOKED"
          : "STANDBY";

  const badgeTone =
    explanation?.status === "generated"
      ? "accent"
      : explanation?.status === "fallback"
        ? "suspicious"
        : "neutral";

  return (
    <Card className="col-span-1 flex flex-col justify-between space-y-4 md:col-span-6 xl:col-span-5">
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-text-primary sm:text-base">
            <MessageSquareText className="h-4 w-4 text-accent" aria-hidden="true" />
            Plain-English Triage Notes
          </h2>
          <Badge tone={badgeTone}>{badgeLabel}</Badge>
        </div>

        {!explanation ? (
          <p className="text-sm text-text-secondary">
            Flagged URLs (Suspicious or High Risk) receive an evidence-grounded explanation
            summarizing model-detected lexical indicators. Safe URLs never invoke the LLM.
          </p>
        ) : explanation.status === "not_required" ? (
          <div className="rounded-lg border border-safe-border bg-safe-bg/60 p-3.5 text-sm text-safe-text">
            <p className="font-medium">No elevated lexical warning required ({verdict}).</p>
            <p className="mt-1 text-xs text-text-secondary">
              The server-side verdict gate skipped the LLM explainer because the calibrated score
              fell below the suspicious threshold.
            </p>
          </div>
        ) : (
          <div className="whitespace-pre-line rounded-lg border border-border-subtle bg-surface-elevated p-3.5 text-sm leading-relaxed text-text-primary">
            {explanation.text}
          </div>
        )}
      </div>

      <div className="flex items-start gap-2 rounded-lg border border-border-subtle bg-bg-main p-3 text-xs text-text-secondary">
        <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-text-muted" aria-hidden="true" />
        <span>
          Explanations are grounded strictly in offline lexical features. They never prove a site
          is malicious or benign—always verify sensitive destinations independently.
        </span>
      </div>
    </Card>
  );
}
