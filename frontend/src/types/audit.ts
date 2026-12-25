export interface EvaluationResult {
  split_strategy: string;
  pr_auc: number;
  roc_auc: number;
  fpr_at_tpr: Record<string, number>;
  threshold: number;
}

export interface GroupedEvaluationResult extends EvaluationResult {
  group_column: string;
}

export interface LeakageAudit {
  overlapping_entities: number;
  random_split_overlap_count: number;
  grouped_split_overlap_count: number;
  interpretation: string;
}

export interface TrainingMetadata {
  dataset_size: number;
  unique_entities: number;
  fold_count: number;
  calibration_method: string;
}

export interface AuditMetricsResponse {
  model_version: string;
  evaluation_dataset: string;
  grouping_column: string;
  random_split: EvaluationResult;
  grouped_split: GroupedEvaluationResult;
  leakage_audit: LeakageAudit;
  training_metadata: TrainingMetadata;
}
