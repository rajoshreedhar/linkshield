export type Verdict = "Safe" | "Suspicious" | "High Risk";
export type ConfidenceLabel = "Low" | "Moderate" | "High";
export type AttributionDirection = "risk_increasing" | "risk_decreasing";

export interface ScanRequest {
  url: string;
}

export interface ModelScores {
  lightgbm: number;
  cnn: number;
  ensemble: number;
}

export interface Thresholds {
  suspicious: number;
  high_risk: number;
}

export interface ExtractedFeatures {
  effective_entity: string;
  subdomain_count: number;
  url_length: number;
  domain_entropy: number;
  path_entropy: number;
  has_userinfo: boolean;
  has_punycode: boolean;
  has_ip_host: boolean;
  is_shortener: boolean;
  shared_hosting_indicator: boolean;
}

export interface Attribution {
  feature: string;
  value: number | string | boolean;
  impact: number;
  direction: AttributionDirection;
  description: string;
}

export interface Explanation {
  status: "generated" | "fallback" | "not_required" | "unavailable";
  text: string | null;
  provider: string | null;
}

export interface ScanMetadata {
  model_version: string;
  feature_version: string;
  llm_invoked: boolean;
}

export interface ScanResponse {
  scan_id: string;
  submitted_url: string;
  verdict: Verdict;
  risk_probability: number;
  confidence_label: ConfidenceLabel;
  model_scores: ModelScores;
  thresholds: Thresholds;
  features: ExtractedFeatures;
  attributions: Attribution[];
  explanation: Explanation;
  metadata: ScanMetadata;
  latency_ms: number;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_version: string | null;
}

export interface ScanTextRequest {
  text: string;
  max_urls?: number;
}

export interface ScanTextResponse {
  extracted_count: number;
  scanned_count: number;
  highest_verdict: Verdict | null;
  summary_counts: Record<string, number>;
  results: ScanResponse[];
  latency_ms: number;
}
