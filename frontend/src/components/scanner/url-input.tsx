"use client";

import type { FormEvent } from "react";
import { AlertCircle, Lock, X } from "lucide-react";
import { Card } from "@/components/ui/card";
import { ScanButton } from "@/components/scanner/scan-button";
import { MAX_URL_LENGTH, PRIVACY_STATEMENT, SAMPLE_TEST_URLS } from "@/lib/constants";

interface UrlInputProps {
  url: string;
  onChange: (value: string) => void;
  onSubmit: (overrideUrl?: string) => Promise<void>;
  onClear: () => void;
  isScanning: boolean;
  error: string | null;
}

export function UrlInput({
  url,
  onChange,
  onSubmit,
  onClear,
  isScanning,
  error,
}: UrlInputProps) {
  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void onSubmit();
  };

  return (
    <Card className="col-span-1 md:col-span-6 xl:col-span-12">
      <form onSubmit={handleSubmit} className="space-y-3" noValidate>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <label
            htmlFor="url-scanner-input"
            className="text-sm font-semibold tracking-tight text-text-primary sm:text-base"
          >
            URL Lexical Scanner
          </label>
          <span className="font-mono text-[11px] text-text-muted">
            {url.length} / {MAX_URL_LENGTH} CHARS
          </span>
        </div>

        <div className="flex flex-col gap-2.5 sm:flex-row">
          <div className="relative min-w-0 flex-1">
            <input
              id="url-scanner-input"
              name="url"
              type="text"
              inputMode="url"
              autoComplete="off"
              autoCorrect="off"
              autoCapitalize="off"
              spellCheck={false}
              maxLength={MAX_URL_LENGTH}
              value={url}
              onChange={(e) => onChange(e.target.value)}
              placeholder="Paste a suspicious URL (e.g. https://example.com/login)"
              disabled={isScanning}
              aria-invalid={Boolean(error)}
              aria-describedby="scanner-privacy-note"
              className="min-h-[44px] w-full rounded-lg border border-border-default bg-bg-main py-2.5 pl-3.5 pr-10 font-mono text-sm text-text-primary placeholder:text-text-muted focus:border-accent focus:outline-none disabled:opacity-60 sm:text-[15px]"
            />
            {url.length > 0 && !isScanning && (
              <button
                type="button"
                onClick={onClear}
                aria-label="Clear URL input"
                className="absolute right-1.5 top-1/2 flex h-9 w-9 -translate-y-1/2 items-center justify-center rounded-md text-text-muted transition-colors hover:bg-surface-hover hover:text-text-primary"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            )}
          </div>
          <ScanButton isLoading={isScanning} disabled={url.trim().length === 0} />
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono text-[11px] text-text-muted uppercase">Samples:</span>
          {SAMPLE_TEST_URLS.map((sample) => (
            <button
              key={sample.label}
              type="button"
              disabled={isScanning}
              onClick={() => void onSubmit(sample.url)}
              className="min-h-[32px] rounded-md border border-border-subtle bg-surface-elevated px-2.5 py-1 font-mono text-[11px] text-text-secondary transition-colors hover:border-border-default hover:bg-surface-hover hover:text-text-primary disabled:opacity-50"
            >
              {sample.label}
            </button>
          ))}
        </div>

        {error && (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-lg border border-high-border bg-high-bg px-3 py-2.5 text-sm text-high-text"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            <span className="min-w-0 break-words">{error}</span>
          </div>
        )}

        <p
          id="scanner-privacy-note"
          className="flex items-start gap-2 text-xs text-text-secondary"
        >
          <Lock className="mt-0.5 h-3.5 w-3.5 shrink-0 text-text-muted" aria-hidden="true" />
          <span>{PRIVACY_STATEMENT}</span>
        </p>
      </form>
    </Card>
  );
}
