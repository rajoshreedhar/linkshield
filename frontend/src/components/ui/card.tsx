import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

interface CardProps {
  children: ReactNode;
  className?: string;
  elevated?: boolean;
}

export function Card({ children, className, elevated = false }: CardProps) {
  return (
    <section
      className={cn(
        "min-w-0 rounded-xl border border-border-default p-4 sm:p-5",
        elevated ? "bg-surface-elevated" : "bg-surface",
        className,
      )}
    >
      {children}
    </section>
  );
}
