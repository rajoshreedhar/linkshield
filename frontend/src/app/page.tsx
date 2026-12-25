"use client";

import { AuditPanel } from "@/components/analysis/audit-panel";
import { AttributionPanel } from "@/components/analysis/attribution-panel";
import { ExplanationCard } from "@/components/analysis/explanation-card";
import { BentoGrid } from "@/components/layout/bento-grid";
import { DashboardShell } from "@/components/layout/dashboard-shell";
import { BatchResultsPanel } from "@/components/scanner/batch-results-panel";
import { ScanResult } from "@/components/scanner/scan-result";
import { UrlInput } from "@/components/scanner/url-input";
import { VerdictCard } from "@/components/scanner/verdict-card";
import { useUrlScan } from "@/hooks/use-url-scan";

export default function HomePage() {
  const {
    mode,
    setMode,
    url,
    setUrl,
    rawText,
    setRawText,
    result,
    batchResult,
    isScanning,
    scanError,
    audit,
    auditLoading,
    auditError,
    health,
    submitScan,
    submitTextScan,
    selectBatchItem,
    clearScan,
    retryAudit,
  } = useUrlScan();

  return (
    <DashboardShell health={health}>
      <BentoGrid>
        <UrlInput
          mode={mode}
          onModeChange={setMode}
          url={url}
          onChange={setUrl}
          rawText={rawText}
          onRawTextChange={setRawText}
          onSubmit={submitScan}
          onSubmitText={submitTextScan}
          onClear={clearScan}
          isScanning={isScanning}
          error={scanError}
        />

        {batchResult && (
          <BatchResultsPanel
            batch={batchResult}
            selectedScanId={result?.scan_id ?? null}
            onSelect={selectBatchItem}
          />
        )}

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
