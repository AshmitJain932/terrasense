import { Link } from "react-router-dom";
import { AssessmentBadge, ErrorBox, JobStatus, LevelBadge, Meter, ReviewBadge, Stat } from "../components/ui";
import { ASSESSMENT_LABEL, cat, date, num, pct } from "../lib/format";
import { useApi } from "../lib/hooks";
import type { Assessment, EvidenceLevel, Job, Review } from "../lib/types";

interface Dash {
  counts: Record<string, number>;
  assessment: Partial<Record<Assessment, number>>;
  review: Partial<Record<Review, number>>;
  evidence_level: Partial<Record<EvidenceLevel, number>>;
  imagery: { sensor: string; assets: number; mean_clear_fraction: number; first: string; last: string }[];
  recent_jobs: Job[];
  recent_observations: { id: string; ref: string; category: string; model_confidence: number; evidence_level: EvidenceLevel;
    system_assessment: Assessment; review_status: Review; after_date: string }[];
  abstention_rate: number;
}

export default function Dashboard() {
  const { data: d, error } = useApi<Dash>("/api/dashboard");
  const total = d ? Object.values(d.assessment).reduce((a, b) => a + (b ?? 0), 0) : 0;
  return (
    <div className="space-y-4 p-4">
      <h1 className="text-xl font-semibold">Monitoring overview</h1>
      <ErrorBox msg={error} />
      {d && (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-7">
            <Stat label="Projects" value={d.counts.projects} />
            <Stat label="Areas" value={d.counts.areas} />
            <Stat label="Imagery assets" value={d.counts.assets} />
            <Stat label="Analyses" value={d.counts.analyses} />
            <Stat label="Observations" value={d.counts.observations} />
            <Stat label="Awaiting review" value={d.counts.pending_review} sub={<Link className="underline" to="/verify">open queue →</Link>} />
            <Stat label="Abstention rate" value={pct(d.abstention_rate)} sub="share assessed “insufficient evidence”" />
          </div>
          <div className="grid gap-3 lg:grid-cols-3">
            <div className="card">
              <h2 className="mb-2 font-semibold">System assessment</h2>
              <table className="w-full text-sm"><tbody>
                {(Object.keys(ASSESSMENT_LABEL) as Assessment[]).map((a) => (
                  <tr key={a}><td className="py-1"><AssessmentBadge a={a} /></td>
                    <td className="w-24"><Meter v={total ? (d.assessment[a] ?? 0) / total : 0} color="#257de0" /></td>
                    <td className="w-10 text-right tabular-nums">{d.assessment[a] ?? 0}</td></tr>
                ))}
              </tbody></table>
              <p className="mt-2 text-xs muted">Policy outcome per observation. Human review is tracked separately.</p>
            </div>
            <div className="card">
              <h2 className="mb-2 font-semibold">Evidence quality &amp; review</h2>
              <div className="flex flex-wrap gap-2 text-sm">
                {(["high", "medium", "low", "unusable"] as EvidenceLevel[]).map((l) => (
                  <span key={l} className="flex items-center gap-1"><LevelBadge l={l} /><span className="tabular-nums">{d.evidence_level[l] ?? 0}</span></span>
                ))}
              </div>
              <div className="mt-3 flex flex-wrap gap-2 text-sm">
                {(Object.keys(d.review) as Review[]).map((r) => (
                  <span key={r} className="flex items-center gap-1"><ReviewBadge r={r} /><span className="tabular-nums">{d.review[r]}</span></span>
                ))}
              </div>
            </div>
            <div className="card">
              <h2 className="mb-2 font-semibold">Imagery inventory</h2>
              {d.imagery.length ? (
                <table className="w-full text-sm"><thead className="text-left text-xs muted"><tr><th>Sensor</th><th>Assets</th><th>Clear</th><th>Span</th></tr></thead>
                  <tbody>{d.imagery.map((i) => (
                    <tr key={i.sensor}><td>{i.sensor}</td><td className="tabular-nums">{i.assets}</td><td>{pct(i.mean_clear_fraction)}</td>
                      <td className="text-xs">{date(i.first)} → {date(i.last)}</td></tr>))}</tbody></table>
              ) : <p className="text-sm muted">No imagery yet - add an area in the Workspace.</p>}
            </div>
          </div>
          <div className="grid gap-3 lg:grid-cols-2">
            <div className="card">
              <h2 className="mb-2 font-semibold">Recent observations</h2>
              <table className="w-full text-sm"><thead className="text-left text-xs muted"><tr><th>Ref</th><th>Category</th><th>Conf.</th><th>Evidence</th><th>Assessment</th><th>Review</th></tr></thead>
                <tbody>{d.recent_observations.map((o) => (
                  <tr key={o.id} className="border-t border-slate-100 dark:border-slate-800">
                    <td className="py-1 font-mono text-xs"><Link className="underline" to={`/verify?obs=${o.id}`}>{o.ref}</Link></td>
                    <td className="capitalize">{cat(o.category)}</td><td className="tabular-nums">{num(o.model_confidence)}</td>
                    <td><LevelBadge l={o.evidence_level} /></td><td><AssessmentBadge a={o.system_assessment} /></td><td><ReviewBadge r={o.review_status} /></td>
                  </tr>))}</tbody></table>
            </div>
            <div className="card">
              <h2 className="mb-2 font-semibold">Recent processing jobs</h2>
              <ul className="space-y-2">{d.recent_jobs.map((j) => (
                <li key={j.id} className="flex justify-between gap-2 border-b border-slate-100 pb-1 dark:border-slate-800">
                  <JobStatus job={j} /><span className="text-xs muted">{j.created_at.slice(0, 16).replace("T", " ")}</span></li>))}
              </ul>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
