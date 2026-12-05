export type Assessment = "supported" | "corroborated" | "contradicted" | "insufficient_evidence" | "likely_false_positive";
export type Review = "pending" | "approved" | "rejected" | "inconclusive" | "needs_more_evidence";
export type EvidenceLevel = "high" | "medium" | "low" | "unusable";

export interface Me {
  id: string;
  email: string;
  full_name: string;
  memberships: { org_id: string; org_name: string; role: string }[];
}
export interface Project {
  id: string;
  name: string;
  description: string;
  domain: string;
  created_at: string;
}
export interface Area {
  id: string;
  project_id: string;
  name: string;
  geometry: GeoJSON.Polygon;
  area_km2: number;
  utm_epsg: number;
  created_at: string;
}
export interface Asset {
  id: string;
  area_id: string;
  provider: string;
  collection: string;
  external_id: string | null;
  sensor: string;
  platform: string | null;
  acquired_at: string | null;
  resolution_m: number;
  band_names: string[];
  cloud_cover: number | null;
  valid_fraction: number | null;
  clear_fraction: number | null;
  sha256: string;
  quality: Record<string, unknown>;
}
export interface Job {
  id: string;
  kind: string;
  status: "queued" | "running" | "succeeded" | "failed";
  progress: number;
  message: string;
  result: Record<string, unknown>;
  error: string | null;
  created_at: string;
}
export interface Analysis {
  id: string;
  project_id: string;
  area_id: string;
  status: Job["status"];
  before_asset_id: string;
  after_asset_id: string;
  sar_before_asset_id: string | null;
  sar_after_asset_id: string | null;
  job_id: string | null;
  config: Record<string, unknown>;
  config_hash: string;
  summary: Record<string, any>;
  provenance?: Record<string, any>;
  created_at: string;
  finished_at: string | null;
}
export interface Alternative {
  code: string;
  strength: number;
  evidence: string;
}
export interface Observation {
  id: string;
  ref: string;
  analysis_id: string;
  area_id: string;
  project_id: string;
  category: string;
  area_m2: number;
  before_date: string;
  after_date: string;
  model_confidence: number;
  pixel_probability_mean: number;
  epistemic_uncertainty: number;
  evidence_quality: number;
  evidence_level: EvidenceLevel;
  quality_breakdown: Record<string, any>;
  system_assessment: Assessment;
  assessment_reasons: string[];
  review_status: Review;
  alternative_explanations: Alternative[];
  temporal_evidence: Record<string, any>;
  sensor_evidence: Record<string, any>;
  spectral_evidence: Record<string, any>;
  evidence_assets: string[];
  centroid: [number, number];
  geometry?: GeoJSON.Polygon;
  review_history?: { decision: Review; previous: Review; comment: string; reviewer_id: string; at: string }[];
  provenance?: Record<string, any>;
}
export interface Scene {
  provider: string;
  collection: string;
  item_id: string;
  acquired_at: string;
  sensor: string;
  platform: string | null;
  cloud_cover: number | null;
  footprint: GeoJSON.Geometry;
  already_ingested: boolean;
  [k: string]: unknown;
}
export interface TimelinePoint {
  asset_id: string;
  date: string;
  sensor: string;
  platform: string | null;
  valid_fraction: number;
  clear_fraction: number;
  usable: boolean;
  stats: Record<string, number | null>;
  external_id: string | null;
}
