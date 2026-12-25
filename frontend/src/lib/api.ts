import { API_BASE_URL, REQUEST_TIMEOUT_MS } from "@/lib/constants";
import type { AuditMetricsResponse } from "@/types/audit";
import type {
  HealthResponse,
  ScanRequest,
  ScanResponse,
  ScanTextRequest,
  ScanTextResponse,
} from "@/types/scan";

export class ApiClientError extends Error {
  readonly code: string;
  readonly status: number;

  constructor(message: string, code = "REQUEST_FAILED", status = 0) {
    super(message);
    this.name = "ApiClientError";
    this.code = code;
    this.status = status;
  }
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        ...(init?.headers ?? {}),
      },
    });

    const data = await response.json().catch(() => null);

    if (!response.ok) {
      const errObj = data?.error;
      throw new ApiClientError(
        errObj?.message || `Request failed with status ${response.status}.`,
        errObj?.code || "HTTP_ERROR",
        response.status,
      );
    }

    return data as T;
  } catch (err) {
    if (err instanceof ApiClientError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiClientError(
        "The LinkShield backend timed out. Please try again.",
        "TIMEOUT",
        408,
      );
    }
    throw new ApiClientError(
      "Unable to reach the LinkShield backend. Confirm the API server is running.",
      "NETWORK_ERROR",
      0,
    );
  } finally {
    clearTimeout(timer);
  }
}

export async function scanUrlRequest(payload: ScanRequest): Promise<ScanResponse> {
  return fetchJson<ScanResponse>("/scan-url", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function scanTextRequest(payload: ScanTextRequest): Promise<ScanTextResponse> {
  return fetchJson<ScanTextResponse>("/scan-text", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function fetchAuditMetrics(): Promise<AuditMetricsResponse> {
  return fetchJson<AuditMetricsResponse>("/audit-metrics", {
    method: "GET",
  });
}

export async function fetchHealthStatus(): Promise<HealthResponse> {
  return fetchJson<HealthResponse>("/health", {
    method: "GET",
  });
}
