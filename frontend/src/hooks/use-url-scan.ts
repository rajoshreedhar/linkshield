"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiClientError,
  fetchAuditMetrics,
  fetchHealthStatus,
  scanTextRequest,
  scanUrlRequest,
} from "@/lib/api";
import { MAX_URL_LENGTH } from "@/lib/constants";
import type { AuditMetricsResponse } from "@/types/audit";
import type { HealthResponse, ScanResponse, ScanTextResponse } from "@/types/scan";

export type ScannerMode = "url" | "text";

export interface UseUrlScanState {
  mode: ScannerMode;
  setMode: (mode: ScannerMode) => void;
  url: string;
  setUrl: (value: string) => void;
  rawText: string;
  setRawText: (value: string) => void;
  result: ScanResponse | null;
  batchResult: ScanTextResponse | null;
  isScanning: boolean;
  scanError: string | null;
  audit: AuditMetricsResponse | null;
  auditLoading: boolean;
  auditError: string | null;
  health: HealthResponse | null;
  submitScan: (overrideUrl?: string) => Promise<void>;
  submitTextScan: () => Promise<void>;
  selectBatchItem: (item: ScanResponse) => void;
  clearScan: () => void;
  retryAudit: () => Promise<void>;
}

export function useUrlScan(): UseUrlScanState {
  const [mode, setMode] = useState<ScannerMode>("url");
  const [url, setUrl] = useState("");
  const [rawText, setRawText] = useState("");
  const [result, setResult] = useState<ScanResponse | null>(null);
  const [batchResult, setBatchResult] = useState<ScanTextResponse | null>(null);
  const [isScanning, setIsScanning] = useState(false);
  const [scanError, setScanError] = useState<string | null>(null);

  const [audit, setAudit] = useState<AuditMetricsResponse | null>(null);
  const [auditLoading, setAuditLoading] = useState(true);
  const [auditError, setAuditError] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const inFlightRef = useRef(false);

  const loadAuditAndHealth = useCallback(async () => {
    setAuditLoading(true);
    setAuditError(null);
    const [auditRes, healthRes] = await Promise.allSettled([
      fetchAuditMetrics(),
      fetchHealthStatus(),
    ]);

    if (auditRes.status === "fulfilled") {
      setAudit(auditRes.value);
    } else {
      const msg =
        auditRes.reason instanceof ApiClientError
          ? auditRes.reason.message
          : "Could not load evaluation audit metrics.";
      setAuditError(msg);
    }

    if (healthRes.status === "fulfilled") {
      setHealth(healthRes.value);
    } else {
      setHealth({ status: "offline", model_loaded: false, model_version: null });
    }
    setAuditLoading(false);
  }, []);

  useEffect(() => {
    void loadAuditAndHealth();
  }, [loadAuditAndHealth]);

  const submitScan = useCallback(
    async (overrideUrl?: string) => {
      if (inFlightRef.current) return;
      const candidate = (overrideUrl ?? url).trim();
      if (!candidate) {
        setScanError("Enter a URL to analyze.");
        return;
      }
      if (candidate.length > MAX_URL_LENGTH) {
        setScanError(`URL exceeds the maximum length of ${MAX_URL_LENGTH} characters.`);
        return;
      }
      if (overrideUrl !== undefined) {
        setMode("url");
        setUrl(overrideUrl);
      }

      inFlightRef.current = true;
      setIsScanning(true);
      setScanError(null);
      setBatchResult(null);

      try {
        const response = await scanUrlRequest({ url: candidate });
        setResult(response);
      } catch (err) {
        setScanError(
          err instanceof ApiClientError
            ? err.message
            : "An unexpected error occurred while scanning the URL.",
        );
      } finally {
        inFlightRef.current = false;
        setIsScanning(false);
      }
    },
    [url],
  );

  const submitTextScan = useCallback(async () => {
    if (inFlightRef.current) return;
    const candidate = rawText.trim();
    if (!candidate) {
      setScanError("Paste an email or message containing one or more URLs.");
      return;
    }

    inFlightRef.current = true;
    setIsScanning(true);
    setScanError(null);

    try {
      const response = await scanTextRequest({ text: candidate, max_urls: 25 });
      setBatchResult(response);
      setResult(response.results[0] ?? null);
      if (response.scanned_count === 0) {
        setScanError("No valid URLs were found in the pasted text.");
      }
    } catch (err) {
      setScanError(
        err instanceof ApiClientError
          ? err.message
          : "An unexpected error occurred while analyzing the pasted text.",
      );
    } finally {
      inFlightRef.current = false;
      setIsScanning(false);
    }
  }, [rawText]);

  const selectBatchItem = useCallback((item: ScanResponse) => {
    setResult(item);
  }, []);

  const clearScan = useCallback(() => {
    setUrl("");
    setRawText("");
    setResult(null);
    setBatchResult(null);
    setScanError(null);
  }, []);

  return {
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
    retryAudit: loadAuditAndHealth,
  };
}
