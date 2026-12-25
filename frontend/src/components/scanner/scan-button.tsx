"use client";

import { Loader2, Search } from "lucide-react";

interface ScanButtonProps {
  isLoading: boolean;
  disabled: boolean;
}

export function ScanButton({ isLoading, disabled }: ScanButtonProps) {
  return (
    <button
      type="submit"
      disabled={disabled || isLoading}
      className="inline-flex min-h-[44px] w-full shrink-0 items-center justify-center gap-2 rounded-lg border border-accent/60 bg-accent/15 px-5 py-2.5 text-sm font-medium text-text-primary transition-colors hover:bg-accent/25 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-50 sm:w-auto"
    >
      {isLoading ? (
        <>
          <Loader2 className="h-4 w-4 animate-spin text-accent" aria-hidden="true" />
          <span>Scanning...</span>
        </>
      ) : (
        <>
          <Search className="h-4 w-4 text-accent" aria-hidden="true" />
          <span>Analyze URL</span>
        </>
      )}
    </button>
  );
}
