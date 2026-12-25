"use client";

import { AuditPanel } from "@/components/analysis/audit-panel";
import { AttributionPanel } from "@/components/analysis/attribution-panel";
import { ExplanationCard } from "@/components/analysis/explanation-card";
import { BentoGrid } from "@/components/layout/bento-grid";
import { DashboardShell } from "@/components/layout/dashboard-shell";
import { ScanResult } from "@/components/scanner/scan-result";
import { UrlInput } from "@/components/scanner/url-input";
import { VerdictCard } from "@/components/scanner/verdict-card";
import { useUrlScan } from "@/hooks/use-url-scan";

export default function HomePage() {
  const {
    url,
    setUrl,
    result,
    isScanning,
    scanError,
    audit,
    auditLoading,
    auditError,
    health,
    submitScan,
    clearScan,
    retryAudit,
  } = useUrlScan();

  return (
    <DashboardShell health={health}>
      <BentoGrid>
        <UrlInput
          url={url}
          onChange={setUrl}
          onSubmit={submitScan}
          onClear={clearScan}
          isScanning={isScanning}
          error={scanError}
        />

        <VerdictCard result={result} isScanning={isScanning} />
        <ScanResult result={result} health={health} isScanning={isScanning} />

        <AttributionPanel
          attributions={result?.attributions ?? null}
          isScanning={isScanning}
        />
        <ExplanationCard
          explanation={result?.explanation ?? null}
          verdict={result?.verdict ?? null}
          isScanning={isScanning}
        />

        <AuditPanel
          audit={audit}
          loading={auditLoading}
          error={auditError}
          onRetry={retryAudit}
        />
      </BentoGrid>
    </DashboardShell>
  );
}
