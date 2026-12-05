import type { Assessment, EvidenceLevel, Review } from "./types";

export const ASSESSMENT_LABEL: Record<Assessment, string> = {
  supported: "Supported",
  corroborated: "Corroborated",
  contradicted: "Contradicted",
  insufficient_evidence: "Insufficient evidence",
  likely_false_positive: "Likely false positive",
};
/** Decision groups. Five states cannot be told apart by hue alone for every viewer (validated with the dataviz
 * CVD checker), so colour encodes three groups and every mark also carries text and an outline style. */
export type AssessGroup = "claim" | "abstain" | "rejected";
export const ASSESSMENT_GROUP: Record<Assessment, AssessGroup> = {
  supported: "claim", corroborated: "claim", insufficient_evidence: "abstain",
  likely_false_positive: "rejected", contradicted: "rejected",
};
// Reference categorical slots 1-3 (blue, orange, aqua): pass all-pairs CVD and normal-vision checks in both modes.
export const GROUP_COLOR: Record<AssessGroup, { light: string; dark: string }> = {
  claim: { light: "#257de0", dark: "#338ced" },
  abstain: { light: "#f47230", dark: "#e76624" },
  rejected: { light: "#00b894", dark: "#00a888" },
};
export const ASSESSMENT_COLOR: Record<Assessment, string> = Object.fromEntries(
  Object.entries(ASSESSMENT_GROUP).map(([a, g]) => [a, GROUP_COLOR[g].light]),
) as Record<Assessment, string>;
export const REVIEW_LABEL: Record<Review, string> = {
  pending: "Pending review",
  approved: "Approved",
  rejected: "Rejected",
  inconclusive: "Inconclusive",
  needs_more_evidence: "More evidence requested",
};
export const LEVEL_COLOR: Record<EvidenceLevel, string> = {
  high: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-200",
  medium: "bg-sky-100 text-sky-800 dark:bg-sky-900/50 dark:text-sky-200",
  low: "bg-amber-100 text-amber-800 dark:bg-amber-900/50 dark:text-amber-200",
  unusable: "bg-rose-100 text-rose-800 dark:bg-rose-900/50 dark:text-rose-200",
};
export const ABSTAIN_TEXT = "Insufficient evidence for a reliable conclusion.";

export const pct = (x: number | null | undefined, d = 0) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);
export const num = (x: number | null | undefined, d = 2) => (x == null ? "–" : x.toFixed(d));
export const date = (s: string | null | undefined) => (s ? s.slice(0, 10) : "–");
export const area = (m2: number) => (m2 >= 1e6 ? `${(m2 / 1e6).toFixed(2)} km²` : m2 >= 1e4 ? `${(m2 / 1e4).toFixed(2)} ha` : `${Math.round(m2)} m²`);
export const cat = (c: string) => c.replaceAll("_", " ");
