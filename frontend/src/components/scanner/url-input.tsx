"use client";

import type { FormEvent } from "react";
import { AlertCircle, FileText, Link2, Lock, X } from "lucide-react";
import { Card } from "@/components/ui/card";
import { ScanButton } from "@/components/scanner/scan-button";
import type { ScannerMode } from "@/hooks/use-url-scan";
import { MAX_URL_LENGTH, PRIVACY_STATEMENT, SAMPLE_TEST_URLS } from "@/lib/constants";

interface UrlInputProps {
  mode: ScannerMode;
  onModeChange: (mode: ScannerMode) => void;
  url: string;
  onChange: (value: string) => void;
  rawText: string;
  onRawTextChange: (value: string) => void;
  onSubmit: (overrideUrl?: string) => Promise<void>;
  onSubmitText: () => Promise<void>;
  onClear: () => void;
  isScanning: boolean;
  error: string | null;
}

export function UrlInput({
  mode,
  onModeChange,
  url,
  onChange,
  rawText,
  onRawTextChange,
  onSubmit,
  onSubmitText,
  onClear,
  isScanning,
  error,
}: UrlInputProps) {
  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (mode === "text") {
      void onSubmitText();
    } else {
      void onSubmit();
    }
  };

  return (
    <Card className="col-span-1 md:col-span-6 xl:col-span-12">
      <form onSubmit={handleSubmit} className="space-y-3" noValidate>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => onModeChange("url")}
              className={`inline-flex min-h-[36px] items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-medium transition-colors ${
                mode === "url"
                  ? "border-accent/60 bg-accent/15 text-text-primary"
                  : "border-border-subtle bg-surface-elevated text-text-secondary hover:text-text-primary"
              }`}
            >
              <Link2 className="h-3.5 w-3.5" aria-hidden="true" />
              Single URL
            </button>
            <button
              type="button"
              onClick={() => onModeChange("text")}
              className={`inline-flex min-h-[36px] items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-medium transition-colors ${
                mode === "text"
                  ? "border-accent/60 bg-accent/15 text-text-primary"
                  : "border-border-subtle bg-surface-elevated text-text-secondary hover:text-text-primary"
              }`}
            >
              <FileText className="h-3.5 w-3.5" aria-hidden="true" />
              Email / Text Paste
            </button>
          </div>
          <span className="font-mono text-[11px] text-text-muted">
            {mode === "url" ? `${url.length} / ${MAX_URL_LENGTH} CHARS` : `${rawText.length} / 20000 CHARS`}
          </span>
        </div>

        {mode === "url" ? (
          <div className="flex flex-col gap-2.5 sm:flex-row">
            <div className="relative min-w-0 flex-1">
              <input
                id="url-scanner-input"
                name="url"
                type="text"
                inputMode="url"
                autoComplete="off"
                spellCheck={false}
                maxLength={MAX_URL_LENGTH}
                value={url}
                onChange={(e) => onChange(e.target.value)}
                placeholder="Paste a suspicious URL (e.g. https://example.com/login)"
                disabled={isScanning}
                aria-label="Suspicious URL input"
                className="min-h-[44px] w-full rounded-lg border border-border-default bg-bg-main py-2.5 pl-3.5 pr-10 font-mono text-sm text-text-primary placeholder:text-text-muted focus:border-accent focus:outline-none disabled:opacity-60"
              />
              {url.length > 0 && !isScanning && (
                <button
                  type="button"
                  onClick={onClear}
                  aria-label="Clear input"
                  className="absolute right-1.5 top-1/2 flex h-9 w-9 -translate-y-1/2 items-center justify-center rounded-md text-text-muted hover:bg-surface-hover hover:text-text-primary"
                >
                  <X className="h-4 w-4" aria-hidden="true" />
                </button>
              )}
            </div>
            <ScanButton isLoading={isScanning} disabled={url.trim().length === 0} />
          </div>
        ) : (
          <div className="space-y-2.5">
            <textarea
              id="email-text-input"
              name="text"
              rows={4}
              maxLength={20000}
              value={rawText}
              onChange={(e) => onRawTextChange(e.target.value)}
              placeholder="Paste an email body, SMS, or message log — LinkShield extracts and triages all URLs (including defanged hxxp:// or [.] links) safely in memory."
              disabled={isScanning}
              aria-label="Email or message text input"
              className="w-full rounded-lg border border-border-default bg-bg-main p-3 font-mono text-xs text-text-primary placeholder:text-text-muted focus:border-accent focus:outline-none disabled:opacity-60 sm:text-sm"
            />
            <div className="flex flex-wrap items-center justify-end gap-2">
              {rawText.length > 0 && !isScanning && (
                <button
                  type="button"
                  onClick={onClear}
                  className="min-h-[44px] rounded-lg border border-border-default bg-surface-elevated px-4 py-2 text-xs font-medium text-text-secondary hover:bg-surface-hover hover:text-text-primary"
                >
                  Clear
                </button>
              )}
              <ScanButton isLoading={isScanning} disabled={rawText.trim().length === 0} />
            </div>
          </div>
        )}

        {mode === "url" && (
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-[11px] text-text-muted uppercase">Samples:</span>
            {SAMPLE_TEST_URLS.map((sample) => (
              <button
                key={sample.label}
                type="button"
                disabled={isScanning}
                onClick={() => void onSubmit(sample.url)}
                className="min-h-[32px] rounded-md border border-border-subtle bg-surface-elevated px-2.5 py-1 font-mono text-[11px] text-text-secondary hover:border-border-default hover:bg-surface-hover hover:text-text-primary disabled:opacity-50"
              >
                {sample.label}
              </button>
            ))}
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-lg border border-high-border bg-high-bg px-3 py-2.5 text-sm text-high-text"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            <span className="min-w-0 break-words">{error}</span>
          </div>
        )}

        <p className="flex items-start gap-2 text-xs text-text-secondary">
          <Lock className="mt-0.5 h-3.5 w-3.5 shrink-0 text-text-muted" aria-hidden="true" />
          <span>{PRIVACY_STATEMENT}</span>
        </p>
      </form>
    </Card>
  );
}
