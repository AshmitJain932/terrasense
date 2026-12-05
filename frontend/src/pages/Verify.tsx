import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import MapView, { type Overlay } from "../components/MapView";
import { AssessmentBadge, Empty, ErrorBox, LevelBadge, ReviewBadge, TrustAxes } from "../components/ui";
import { api, qs } from "../lib/api";
import { ABSTAIN_TEXT, ASSESSMENT_LABEL, REVIEW_LABEL, area as fmtArea, cat, date, num, pct } from "../lib/format";
import { useApi, useAuthImage } from "../lib/hooks";
import { can, useScope } from "../lib/scope";
import type { Assessment, EvidenceLevel, Observation, Review } from "../lib/types";

export default function Verify() {
  const s = useScope();
  const [params, setParams] = useSearchParams();
  const [review, setReview] = useState<Review | "">("pending");
  const [assessment, setAssessment] = useState<Assessment | "">("");
  const [level, setLevel] = useState<EvidenceLevel | "">("");
  const [scope, setScope] = useState<"area" | "project" | "all">("project");
  const list = useApi<Observation[]>(`/api/observations${qs({
    review_status: review, assessment, evidence_level: level, geometry: false, limit: 500,
    project_id: scope === "project" ? s.projectId : undefined, area_id: scope === "area" ? s.areaId : undefined })}`);
  const selId = params.get("obs");
  const detail = useApi<Observation>(selId ? `/api/observations/${selId}` : null);
  return (
    <div className="flex h-full">
      <div className="flex w-[24rem] shrink-0 flex-col border-r border-slate-200 dark:border-slate-800">
        <div className="space-y-2 border-b border-slate-200 p-3 dark:border-slate-800">
          <h1 className="font-semibold">Verification queue</h1>
          <div className="grid grid-cols-2 gap-2">
            <select className="input" value={review} onChange={(e) => setReview(e.target.value as Review | "")} aria-label="review status">
              <option value="">any review status</option>
              {Object.entries(REVIEW_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
            <select className="input" value={assessment} onChange={(e) => setAssessment(e.target.value as Assessment | "")} aria-label="assessment">
              <option value="">any assessment</option>
              {Object.entries(ASSESSMENT_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
            <select className="input" value={level} onChange={(e) => setLevel(e.target.value as EvidenceLevel | "")} aria-label="evidence level">
              <option value="">any evidence level</option>{["high", "medium", "low", "unusable"].map((l) => <option key={l}>{l}</option>)}</select>
            <select className="input" value={scope} onChange={(e) => setScope(e.target.value as typeof scope)} aria-label="scope">
              <option value="area">current area</option><option value="project">current project</option><option value="all">all projects</option></select>
          </div>
        </div>
        <div className="flex-1 overflow-y-auto">
          <ErrorBox msg={list.error} />
          {list.data?.length === 0 && <div className="p-3"><Empty>No observations match.</Empty></div>}
          {list.data?.map((o) => (
            <button key={o.id} onClick={() => setParams({ obs: o.id })}
              className={`block w-full border-b border-slate-100 px-3 py-2 text-left text-sm hover:bg-slate-50 dark:border-slate-800 dark:hover:bg-slate-900 ${o.id === selId ? "bg-brand-50 dark:bg-brand-700/20" : ""}`}>
              <div className="flex items-center justify-between"><span className="font-mono text-xs">{o.ref}</span><ReviewBadge r={o.review_status} /></div>
              <div className="capitalize">{cat(o.category)} · {fmtArea(o.area_m2)}</div>
              <div className="mt-1 flex flex-wrap items-center gap-1 text-xs"><AssessmentBadge a={o.system_assessment} />
                <span className="muted">conf {num(o.model_confidence)}</span><LevelBadge l={o.evidence_level} /></div>
            </button>))}
        </div>
      </div>
      <div className="min-w-0 flex-1 overflow-y-auto">
        {!selId ? <div className="p-6"><Empty>Select an observation to review its evidence.</Empty></div>
          : detail.data ? <Detail o={detail.data} canReview={can(s.role, "review")} onReviewed={() => { detail.reload(); list.reload(); }} />
            : <ErrorBox msg={detail.error} />}
      </div>
    </div>
  );
}

function Detail({ o, canReview, onReviewed }: { o: Observation; canReview: boolean; onReviewed: () => void }) {
  const [which, setWhich] = useState<"before" | "after">("after");
  const [assetIds] = useMemo(() => [o.evidence_assets], [o]);
  const beforeImg = useAuthImage(`/api/assets/${assetIds[0]}/quicklook.png`);
  const afterImg = useAuthImage(`/api/assets/${assetIds[1]}/quicklook.png`);
  const [bounds, setBounds] = useState<Overlay["coordinates"] | null>(null);
  useEffect(() => { api.get<{ coordinates: Overlay["coordinates"] }>(`/api/assets/${assetIds[1]}/bounds`).then((b) => setBounds(b.coordinates)); }, [assetIds]);
  const url = which === "before" ? beforeImg.url : afterImg.url;
  const overlays = url && bounds ? [{ id: "ql", url, coordinates: bounds, opacity: 1 }] : [];
  const fc: GeoJSON.FeatureCollection | null = o.geometry ? { type: "FeatureCollection", features: [{ type: "Feature", geometry: o.geometry,
    properties: { id: o.id, system_assessment: o.system_assessment } }] } : null;
  const abstained = o.system_assessment === "insufficient_evidence";
  const t = o.temporal_evidence; const sv = o.sensor_evidence; const qb = o.quality_breakdown;
  return (
    <div className="space-y-3 p-4">
      <div className="flex flex-wrap items-baseline gap-3">
        <h2 className="font-mono text-lg font-semibold">{o.ref}</h2>
        <span className="capitalize">{cat(o.category)}</span>
        <span className="muted text-sm">{fmtArea(o.area_m2)} · {date(o.before_date)} → {date(o.after_date)} · centroid {o.centroid[1].toFixed(5)}, {o.centroid[0].toFixed(5)}</span>
      </div>
      {abstained && <div className="rounded-lg border border-amber-400 bg-amber-50 p-2 text-sm font-medium text-amber-900 dark:bg-amber-950 dark:text-amber-200">{ABSTAIN_TEXT}</div>}
      <TrustAxes conf={o.model_confidence} eq={o.evidence_quality} level={o.evidence_level} assessment={o.system_assessment} review={o.review_status} />
      <div className="grid gap-3 xl:grid-cols-2">
        <div className="card !p-0 overflow-hidden">
          <div className="flex items-center gap-2 border-b border-slate-200 p-2 text-sm dark:border-slate-800">
            {(["before", "after"] as const).map((w) => <button key={w} className={w === which ? "btn-primary" : "btn-ghost"} onClick={() => setWhich(w)}>
              {w === "before" ? `Before ${date(o.before_date)}` : `After ${date(o.after_date)}`}</button>)}
            <span className="ml-auto text-xs muted">true-colour quicklook, area grid</span>
          </div>
          <MapView className="h-80 w-full" area={o.geometry} observations={fc} overlays={overlays} selectedId={o.id} />
        </div>
        <div className="card space-y-2 text-sm">
          <h3 className="font-semibold">Why the system concluded this</h3>
          <ul className="list-disc space-y-0.5 pl-5">{o.assessment_reasons.map((r, i) => <li key={i}>{r}</li>)}</ul>
          <h3 className="pt-2 font-semibold">Alternative explanations</h3>
          {o.alternative_explanations.length ? <ul className="space-y-1">{o.alternative_explanations.map((a) => (
            <li key={a.code} className="flex gap-2"><span className="w-10 tabular-nums">{num(a.strength)}</span>
              <span><b className="capitalize">{cat(a.code)}</b> - {a.evidence}</span></li>))}</ul> : <p className="muted">None triggered by the measured evidence.</p>}
        </div>
      </div>
      <div className="grid gap-3 lg:grid-cols-3">
        <div className="card text-sm">
          <h3 className="mb-1 font-semibold">Evidence quality breakdown</h3>
          <dl className="grid grid-cols-2 gap-x-2 text-xs">
            <dt className="muted">Clear in both dates</dt><dd>{pct(qb.clear_in_both_dates)}</dd>
            <dt className="muted">Cloud before / after</dt><dd>{pct(qb.cloud_before)} / {pct(qb.cloud_after)}</dd>
            <dt className="muted">Shadow before / after</dt><dd>{pct(qb.shadow_before)} / {pct(qb.shadow_after)}</dd>
            <dt className="muted">Registration</dt><dd>{qb.registration_reliable ? "reliable" : "unreliable"}, residual {num(qb.registration_residual_px)} px</dd>
            <dt className="muted">Sun elevation Δ</dt><dd>{qb.sun_elevation_difference_deg == null ? "unknown" : `${num(qb.sun_elevation_difference_deg, 1)}°`}</dd>
            <dt className="muted">Mask method factor</dt><dd>{qb.mask_method_factor}</dd>
          </dl>
          <p className="mt-2 text-xs muted">Measured from data; independent of the model. Epistemic uncertainty (ensemble mutual information): {num(o.epistemic_uncertainty, 4)}.</p>
        </div>
        <div className="card text-sm">
          <h3 className="mb-1 font-semibold">Temporal evidence</h3>
          <p><b className="capitalize">{cat(t.status ?? "not evaluated")}</b>{t.index && <span className="muted"> · {t.index}</span>}</p>
          {t.reason && <p className="text-xs muted">{t.reason}</p>}
          {t.n_baseline != null && <p className="text-xs">Baseline: {t.n_baseline} clear obs.{t.baseline_rmse != null && `, RMSE ${num(t.baseline_rmse, 3)}`} · after-date z {num(t.after_date_z)} · within seasonal envelope: {String(t.within_seasonal_envelope)}</p>}
          {t.post_observations?.length > 0 && <table className="mt-1 w-full text-xs"><thead className="muted text-left"><tr><th>Later date</th><th>Value</th><th>z</th></tr></thead>
            <tbody>{t.post_observations.map((p: { date: string; value: number; z: number }) => <tr key={p.date}><td>{date(p.date)}</td><td>{num(p.value, 3)}</td><td>{num(p.z)}</td></tr>)}</tbody></table>}
        </div>
        <div className="card text-sm">
          <h3 className="mb-1 font-semibold">Cross-sensor evidence</h3>
          <p><b className="capitalize">{cat(sv.agreement ?? "not available")}</b></p>
          {sv.reason && <p className="text-xs muted">{sv.reason}</p>}
          {sv.z != null && <p className="text-xs">VV log-ratio {num(sv.mean_log_ratio_db)} dB vs background {num(sv.background_median_db)} dB (z {num(sv.z)})</p>}
          <p className="mt-2 text-xs muted">Sensors that disagree are shown as disagreement; they are never averaged away.</p>
        </div>
      </div>
      <ReviewBox o={o} canReview={canReview} onReviewed={onReviewed} />
      <div className="grid gap-3 lg:grid-cols-2">
        <div className="card text-sm">
          <h3 className="mb-1 font-semibold">Review history</h3>
          {o.review_history?.length ? <ul className="space-y-1 text-xs">{o.review_history.map((h, i) => (
            <li key={i}>{h.at.slice(0, 16).replace("T", " ")} · {REVIEW_LABEL[h.previous]} → <b>{REVIEW_LABEL[h.decision]}</b>{h.comment && <> - “{h.comment}”</>}</li>))}</ul>
            : <p className="text-xs muted">Not reviewed yet.</p>}
        </div>
        <div className="card text-sm">
          <h3 className="mb-1 font-semibold">Provenance</h3>
          <dl className="grid grid-cols-[8rem_1fr] gap-x-2 text-xs">
            <dt className="muted">Model</dt><dd>{o.provenance?.model?.name} · v{o.provenance?.model?.version_id}</dd>
            <dt className="muted">Confidence method</dt><dd>{o.provenance?.verifier?.method ?? (o.provenance?.verifier?.sha256 ? "object verifier" : "–")}</dd>
            <dt className="muted">Config hash</dt><dd className="font-mono">{o.provenance?.config_hash?.slice(0, 16)}</dd>
            <dt className="muted">Code version</dt><dd className="font-mono">{String(o.provenance?.code_version ?? "–").slice(0, 16)}</dd>
            <dt className="muted">Input assets</dt><dd className="font-mono break-all">{o.evidence_assets.map((x) => x.slice(0, 8)).join(", ")}</dd>
          </dl>
        </div>
      </div>
    </div>
  );
}

function ReviewBox({ o, canReview, onReviewed }: { o: Observation; canReview: boolean; onReviewed: () => void }) {
  const [comment, setComment] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  async function decide(decision: Review) {
    setBusy(true); setErr(null);
    try {
      await api.post(`/api/observations/${o.id}/review`, { decision, comment });
      setComment(""); onReviewed();
    } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  }
  if (!canReview) return <div className="card text-sm muted">Your role cannot record review decisions.</div>;
  return (
    <div className="card space-y-2">
      <h3 className="font-semibold">Human review</h3>
      <p className="text-xs muted">Your decision is recorded with your identity in the audit log. It does not change the model confidence or the system assessment.</p>
      <textarea className="input" rows={2} maxLength={4000} placeholder="Comment (required to reject or mark inconclusive)" value={comment} onChange={(e) => setComment(e.target.value)} />
      <ErrorBox msg={err} />
      <div className="flex flex-wrap gap-2">
        <button className="btn-primary" disabled={busy} onClick={() => decide("approved")}>Approve</button>
        <button className="btn-ghost" disabled={busy || !comment.trim()} onClick={() => decide("rejected")}>Reject</button>
        <button className="btn-ghost" disabled={busy || !comment.trim()} onClick={() => decide("inconclusive")}>Inconclusive</button>
        <button className="btn-ghost" disabled={busy} onClick={() => decide("needs_more_evidence")}>Request more evidence</button>
      </div>
    </div>
  );
}
