import type { ReactNode } from "react";
import { Header } from "@/components/layout/header";
import type { HealthResponse } from "@/types/scan";

interface DashboardShellProps {
  health: HealthResponse | null;
  children: ReactNode;
}

export function DashboardShell({ health, children }: DashboardShellProps) {
  return (
    <div className="min-h-screen w-full overflow-x-hidden bg-bg-main text-text-primary">
      <Header health={health} />
      <main className="mx-auto w-full max-w-7xl px-4 py-5 sm:px-6 sm:py-6 lg:px-8">
        {children}
      </main>
    </div>
  );
}
