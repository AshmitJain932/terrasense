import type { ReactNode } from "react";
import { ASSESSMENT_COLOR, ASSESSMENT_GROUP, ASSESSMENT_LABEL, LEVEL_COLOR, REVIEW_LABEL, num, pct } from "../lib/format";
import type { Assessment, EvidenceLevel, Job, Review } from "../lib/types";

export function AssessmentBadge({ a }: { a: Assessment }) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-300 px-2 py-0.5 text-xs font-medium dark:border-slate-700">
      <span className={`h-2.5 w-2.5 ${a === "corroborated" ? "ring-2 ring-offset-1 ring-slate-400 dark:ring-offset-slate-900" : ""} ${ASSESSMENT_GROUP[a] === "rejected" ? "rotate-45 rounded-[1px]" : "rounded-full"}`}
        style={{ background: ASSESSMENT_COLOR[a] }} aria-hidden />
      {ASSESSMENT_LABEL[a]}
    </span>
  );
}

export function LevelBadge({ l }: { l: EvidenceLevel }) {
  return <span className={`rounded-full px-2 py-0.5 text-xs font-medium ${LEVEL_COLOR[l]}`}>{l}</span>;
}

export function ReviewBadge({ r }: { r: Review }) {
  const c = r === "approved" ? "border-emerald-500 text-emerald-700 dark:text-emerald-300"
    : r === "rejected" ? "border-rose-500 text-rose-700 dark:text-rose-300"
    : r === "pending" ? "border-slate-400 text-slate-600 dark:text-slate-300" : "border-amber-500 text-amber-700 dark:text-amber-300";
  return <span className={`rounded-full border px-2 py-0.5 text-xs font-medium ${c}`}>{REVIEW_LABEL[r]}</span>;
}

/** The three trust axes, always shown side by side and never merged into one score. */
export function TrustAxes({ conf, eq, level, assessment, review, compact }: {
  conf: number; eq: number; level: EvidenceLevel; assessment: Assessment; review: Review; compact?: boolean;
}) {
  return (
    <div className={`grid ${compact ? "grid-cols-3 gap-2" : "grid-cols-1 gap-3 sm:grid-cols-3"}`}>
      <Axis title="Model confidence" hint="Calibrated detector probability - not the probability that an event happened">
        <Meter v={conf} color="#2563eb" /> <span className="text-sm font-semibold">{num(conf)}</span>
      </Axis>
      <Axis title="Evidence quality" hint="Measured data quality: clear pixels in both dates, registration, illumination, mask method">
        <Meter v={eq} color="#059669" /> <span className="text-sm font-semibold">{num(eq)}</span> <LevelBadge l={level} />
      </Axis>
      <Axis title="Verification status" hint="System assessment (policy) and human review are separate">
        <div className="flex flex-wrap gap-1"><AssessmentBadge a={assessment} /><ReviewBadge r={review} /></div>
      </Axis>
    </div>
  );
}

function Axis({ title, hint, children }: { title: string; hint: string; children: ReactNode }) {
  return (
    <div className="rounded-lg border border-slate-200 p-2 dark:border-slate-800" title={hint}>
      <div className="label">{title}</div>
      <div className="flex flex-wrap items-center gap-2">{children}</div>
    </div>
  );
}

export function Meter({ v, color }: { v: number; color: string }) {
  return (
    <div className="h-2 w-20 overflow-hidden rounded bg-slate-200 dark:bg-slate-800" aria-label={pct(v)}>
      <div className="h-full" style={{ width: `${Math.max(0, Math.min(1, v)) * 100}%`, background: color }} />
    </div>
  );
}

export function Stat({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="card">
      <div className="label">{label}</div>
      <div className="text-2xl font-semibold">{value}</div>
      {sub && <div className="mt-1 text-xs muted">{sub}</div>}
    </div>
  );
}

export function ErrorBox({ msg }: { msg: string | null | undefined }) {
  if (!msg) return null;
  return <div role="alert" className="rounded-lg border border-rose-300 bg-rose-50 p-2 text-sm text-rose-800 dark:border-rose-800 dark:bg-rose-950 dark:text-rose-200">{msg}</div>;
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="rounded-lg border border-dashed border-slate-300 p-6 text-center text-sm muted dark:border-slate-700">{children}</div>;
}

export function Spinner() {
  return <span className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-brand-500 border-t-transparent" />;
}

export function JobStatus({ job }: { job: Job | null }) {
  if (!job) return null;
  const color = job.status === "failed" ? "text-rose-600" : job.status === "succeeded" ? "text-emerald-600" : "text-sky-600";
  return (
    <div className="text-xs">
      <span className={`font-semibold ${color}`}>{job.kind}: {job.status}</span>
      {job.status === "running" && <> · {pct(job.progress)} {job.message}</>}
      {job.error && <div className="mt-1 text-rose-600">{job.error}</div>}
    </div>
  );
}

/** Map legend: three colour groups, five labelled states, outline style as secondary encoding. */
export function AssessmentLegend() {
  const rows: [Assessment, string][] = [
    ["supported", "solid outline"], ["corroborated", "thick outline"], ["insufficient_evidence", "solid outline"],
    ["likely_false_positive", "dashed outline"], ["contradicted", "dashed outline"],
  ];
  return (
    <div className="space-y-1 text-xs">
      {rows.map(([a, how]) => (
        <div key={a} className="flex items-center gap-2">
          <span className="h-3 w-4 rounded-sm" style={{ background: ASSESSMENT_COLOR[a], opacity: 0.8 }} />
          <span>{ASSESSMENT_LABEL[a]}</span><span className="muted">· {how}</span>
        </div>
      ))}
    </div>
  );
}
