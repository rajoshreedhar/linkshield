export function formatPercent(probability: number, decimals = 1): string {
  const clamped = Math.min(Math.max(probability, 0), 1);
  return `${(clamped * 100).toFixed(decimals)}%`;
}

export function formatScore(value: number, decimals = 4): string {
  return value.toFixed(decimals);
}

export function formatFeatureValue(value: number | string | boolean): string {
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (typeof value === "number") {
    return Number.isInteger(value) ? String(value) : value.toFixed(3);
  }
  return value;
}

export function cn(...classes: Array<string | false | null | undefined>): string {
  return classes.filter(Boolean).join(" ");
}
