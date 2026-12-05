import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import MapView, { type Overlay } from "../components/MapView";
import { AssessmentBadge, AssessmentLegend, Empty, ErrorBox, JobStatus, LevelBadge, Spinner } from "../components/ui";
import { api } from "../lib/api";
import { area as fmtArea, cat, date, num, pct } from "../lib/format";
import { useApi, useAuthImage, useJobPoll } from "../lib/hooks";
import { can, useScope } from "../lib/scope";
import type { Analysis, Asset, Job, Observation, Scene } from "../lib/types";

type Tab = "areas" | "imagery" | "analyse" | "water";

export default function Workspace() {
  const s = useScope();
  const [tab, setTab] = useState<Tab>(s.areaId ? "analyse" : "areas");
  const [drawing, setDrawing] = useState(false);
  const [drawn, setDrawn] = useState<GeoJSON.Polygon | null>(null);
  const [overlays, setOverlays] = useState<Overlay[]>([]);
  const [analysisId, setAnalysisId] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const assets = useApi<Asset[]>(s.areaId ? `/api/areas/${s.areaId}/assets` : null);
  const geo = useApi<GeoJSON.FeatureCollection>(analysisId ? `/api/analyses/${analysisId}/observations.geojson` : null);
  useEffect(() => { setOverlays([]); setAnalysisId(null); setSelected(null); }, [s.areaId]);

  return (
    <div className="flex h-full">
      <div className="w-[26rem] shrink-0 space-y-3 overflow-y-auto border-r border-slate-200 p-3 dark:border-slate-800">
        <div className="flex gap-1 rounded-lg bg-slate-100 p-1 text-sm dark:bg-slate-800">
          {([["areas", "1 · Area"], ["imagery", "2 · Imagery"], ["analyse", "3 · Analyse"], ["water", "Water"]] as const).map(([t, l]) => (
            <button key={t} onClick={() => setTab(t)} className={`flex-1 rounded-md py-1 ${tab === t ? "bg-white font-semibold shadow dark:bg-slate-900" : ""}`}>{l}</button>
          ))}
        </div>
        {tab === "areas" && <AreasPanel drawing={drawing} setDrawing={setDrawing} drawn={drawn} setDrawn={setDrawn} />}
        {tab === "imagery" && <ImageryPanel assets={assets.data ?? []} reload={assets.reload} setOverlays={setOverlays} />}
        {tab === "analyse" && <AnalysePanel assets={assets.data ?? []} analysisId={analysisId} setAnalysisId={setAnalysisId}
          setOverlays={setOverlays} selected={selected} setSelected={setSelected} />}
        {tab === "water" && <WaterPanel assets={assets.data ?? []} setOverlays={setOverlays} />}
      </div>
      <div className="relative min-w-0 flex-1">
        <MapView area={drawn ?? s.area?.geometry} observations={geo.data} overlays={overlays} selectedId={selected}
          onSelect={setSelected} drawing={drawing} onDrawn={(p) => { setDrawn(p); setDrawing(false); }} />
        {drawing && <div className="absolute left-3 top-3 rounded-lg bg-orange-500 px-3 py-1.5 text-sm text-white shadow">
          Click to add vertices · double-click to finish</div>}
        {geo.data && <div className="absolute bottom-8 right-3 rounded-lg bg-white/90 p-2 shadow dark:bg-slate-900/90"><AssessmentLegend /></div>}
      </div>
    </div>
  );
}

function AreasPanel({ drawing, setDrawing, drawn, setDrawn }: {
  drawing: boolean; setDrawing: (b: boolean) => void; drawn: GeoJSON.Polygon | null; setDrawn: (p: GeoJSON.Polygon | null) => void;
}) {
  const s = useScope();
  const [pname, setPname] = useState("");
  const [domain, setDomain] = useState("infrastructure");
  const [aname, setAname] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const analyst = can(s.role, "analyse");
  async function createProject() {
    setErr(null);
    try {
      const p = await api.post<{ id: string }>("/api/projects", { name: pname, domain });
      setPname(""); s.reloadProjects(); s.setProjectId(p.id);
    } catch (e) { setErr((e as Error).message); }
  }
  async function saveArea() {
    if (!drawn || !s.projectId) return;
    setErr(null);
    try {
      const a = await api.post<{ id: string }>(`/api/projects/${s.projectId}/areas`, { name: aname || "Area", geometry: drawn });
      setDrawn(null); setAname(""); s.reloadAreas(); s.setAreaId(a.id);
    } catch (e) { setErr((e as Error).message); }
  }
  return (
    <div className="space-y-3">
      <ErrorBox msg={err} />
      {!analyst && <p className="text-sm muted">Your role ({s.role}) can view but not create projects or areas.</p>}
      <div className="card space-y-2">
        <h3 className="font-semibold">New project</h3>
        <input className="input" placeholder="e.g. Coastal road resilience" value={pname} onChange={(e) => setPname(e.target.value)} />
        <select className="input" value={domain} onChange={(e) => setDomain(e.target.value)}>
          {["infrastructure", "disaster", "environment", "agriculture", "other"].map((d) => <option key={d}>{d}</option>)}
        </select>
        <button className="btn-primary" disabled={!analyst || pname.length < 1} onClick={createProject}>Create project</button>
      </div>
      <div className="card space-y-2">
        <h3 className="font-semibold">Area of interest</h3>
        <p className="text-xs muted">Polygon, 0.01-2,500 km², WGS84. Draw on the map, or paste GeoJSON.</p>
        <div className="flex gap-2">
          <button className="btn-ghost" disabled={!analyst || !s.projectId} onClick={() => { setDrawn(null); setDrawing(!drawing); }}>
            {drawing ? "Cancel drawing" : "Draw polygon"}</button>
          <button className="btn-ghost" disabled={!analyst} onClick={() => {
            const t = prompt("Paste a GeoJSON Polygon geometry");
            if (!t) return;
            try { const g = JSON.parse(t); setDrawn(g.type === "Feature" ? g.geometry : g); } catch { setErr("not valid JSON"); }
          }}>Paste GeoJSON</button>
        </div>
        {drawn && <>
          <input className="input" placeholder="Area name" value={aname} onChange={(e) => setAname(e.target.value)} />
          <button className="btn-primary" onClick={saveArea}>Save area</button>
        </>}
      </div>
      <div className="card">
        <h3 className="mb-1 font-semibold">Areas in project</h3>
        {s.areas.length ? <ul className="text-sm">{s.areas.map((a) => (
          <li key={a.id}><button className={`underline-offset-2 hover:underline ${a.id === s.areaId ? "font-semibold" : ""}`}
            onClick={() => s.setAreaId(a.id)}>{a.name}</button> <span className="muted">· {a.area_km2.toFixed(2)} km² · EPSG:{a.utm_epsg}</span></li>))}</ul>
          : <Empty>No areas yet.</Empty>}
      </div>
    </div>
  );
}

function ImageryPanel({ assets, reload, setOverlays }: { assets: Asset[]; reload: () => void; setOverlays: (o: Overlay[]) => void }) {
  const s = useScope();
  const [collection, setCollection] = useState("sentinel-2-l2a");
  const [start, setStart] = useState("2024-01-01");
  const [end, setEnd] = useState("2024-12-31");
  const [maxCloud, setMaxCloud] = useState(30);
  const [scenes, setScenes] = useState<Scene[] | null>(null);
  const [pick, setPick] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const job = useJobPoll(jobId, reload);
  const [view, setView] = useState<string | null>(null);
  const ql = useAuthImage(view ? `/api/assets/${view}/quicklook.png` : null);
  useEffect(() => {
    if (!view || !ql.url) return setOverlays([]);
    api.get<{ coordinates: Overlay["coordinates"] }>(`/api/assets/${view}/bounds`)
      .then((b) => setOverlays([{ id: "ql", url: ql.url!, coordinates: b.coordinates, opacity: 1 }]));
  }, [view, ql.url, setOverlays]);
  const analyst = can(s.role, "analyse");
  if (!s.areaId) return <Empty>Select or create an area first.</Empty>;

  async function search() {
    setBusy(true); setErr(null);
    try {
      setScenes(await api.post<Scene[]>(`/api/areas/${s.areaId}/scenes/search`, {
        collection, start: `${start}T00:00:00Z`, end: `${end}T23:59:59Z`, max_cloud: collection === "sentinel-1-rtc" ? null : maxCloud, limit: 100 }));
      setPick(new Set());
    } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  }
  async function ingest() {
    setErr(null);
    try {
      const sel = (scenes ?? []).filter((x) => pick.has(x.item_id));
      const j = await api.post<Job>(`/api/areas/${s.areaId}/ingest`, { collection, item_ids: sel.map((x) => x.item_id), scenes: sel });
      setJobId(j.id);
    } catch (e) { setErr((e as Error).message); }
  }
  async function buildMemory() {
    setErr(null);
    try {
      const j = await api.post<Job>(`/api/areas/${s.areaId}/temporal-memory`, {
        collection: collection === "landsat-c2-l2" ? collection : "sentinel-2-l2a",
        start: `${start}T00:00:00Z`, end: `${end}T23:59:59Z`, max_cloud: 60, max_scenes: 120 });
      setJobId(j.id);
    } catch (e) { setErr((e as Error).message); }
  }
  async function upload(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault(); setErr(null); setBusy(true);
    try {
      await api.form(`/api/areas/${s.areaId}/upload`, new FormData(e.currentTarget));
      reload(); (e.target as HTMLFormElement).reset();
    } catch (er) { setErr((er as Error).message); } finally { setBusy(false); }
  }
  return (
    <div className="space-y-3">
      <ErrorBox msg={err} />
      <div className="card space-y-2">
        <h3 className="font-semibold">Search open catalogues</h3>
        <select className="input" value={collection} onChange={(e) => setCollection(e.target.value)}>
          <option value="sentinel-2-l2a">Sentinel-2 L2A (Earth Search, AWS)</option>
          <option value="sentinel-1-rtc">Sentinel-1 RTC (Planetary Computer)</option>
          <option value="landsat-c2-l2">Landsat C2 L2 (Planetary Computer)</option>
        </select>
        <div className="grid grid-cols-3 gap-2">
          <input className="input" type="date" value={start} onChange={(e) => setStart(e.target.value)} aria-label="start" />
          <input className="input" type="date" value={end} onChange={(e) => setEnd(e.target.value)} aria-label="end" />
          <input className="input" type="number" min={0} max={100} value={maxCloud} onChange={(e) => setMaxCloud(+e.target.value)} aria-label="max cloud %" title="max scene cloud %" />
        </div>
        <div className="flex flex-wrap gap-2">
          <button className="btn-primary" onClick={search} disabled={busy}>{busy ? <Spinner /> : "Search"}</button>
          <button className="btn-ghost" disabled={!analyst || !pick.size} onClick={ingest}>Ingest {pick.size || ""} selected</button>
          <button className="btn-ghost" disabled={!analyst || collection === "sentinel-1-rtc"} onClick={buildMemory}
            title="Ingest every usable scene in the date range into the area's Temporal Earth Memory">Build temporal memory</button>
        </div>
        <JobStatus job={job} />
        {scenes && (scenes.length ? (
          <div className="max-h-64 overflow-y-auto text-xs">
            <table className="w-full"><thead className="text-left muted"><tr><th /><th>Date</th><th>Platform</th><th>Cloud</th><th /></tr></thead>
              <tbody>{scenes.map((sc) => (
                <tr key={sc.item_id} className="border-t border-slate-100 dark:border-slate-800">
                  <td><input type="checkbox" disabled={sc.already_ingested} checked={pick.has(sc.item_id)} onChange={(e) => {
                    const n = new Set(pick); if (e.target.checked) n.add(sc.item_id); else n.delete(sc.item_id); setPick(n);
                  }} /></td>
                  <td>{date(sc.acquired_at)}</td><td>{sc.platform}</td><td>{sc.cloud_cover == null ? "–" : `${sc.cloud_cover.toFixed(0)}%`}</td>
                  <td className="muted">{sc.already_ingested ? "ingested" : ""}</td></tr>))}</tbody></table>
          </div>) : <Empty>No scenes found for this area and period.</Empty>)}
      </div>
      <form className="card space-y-2" onSubmit={upload}>
        <h3 className="font-semibold">Upload GeoTIFF</h3>
        <p className="text-xs muted">Untrusted input: validated (format, CRS, size, decode) and resampled onto the area grid. Embedded metadata is stored as inert text.</p>
        <input className="input" name="file" type="file" accept=".tif,.tiff,image/tiff" required />
        <input className="input" name="band_names" placeholder="B02,B03,B04,B05,B06,B07,B08,B8A,B11,B12" required />
        <div className="grid grid-cols-3 gap-2">
          <select className="input" name="sensor">{["sentinel-2", "landsat", "sentinel-1", "other"].map((x) => <option key={x}>{x}</option>)}</select>
          <input className="input" name="acquired_at" type="datetime-local" required />
          <input className="input" name="scale" defaultValue="0.0001" title="DN → reflectance scale" />
        </div>
        <button className="btn-ghost" disabled={!analyst || busy}>Upload</button>
      </form>
      <div className="card">
        <h3 className="mb-1 font-semibold">Assets in area ({assets.length})</h3>
        {assets.length ? <div className="max-h-72 overflow-y-auto"><table className="w-full text-xs"><thead className="text-left muted"><tr><th>Date</th><th>Sensor</th><th title="share of the area covered by the scene">Cover</th><th title="share of the area clear of cloud/shadow">Clear</th><th /></tr></thead>
          <tbody>{assets.map((a) => (
            <tr key={a.id} className="border-t border-slate-100 dark:border-slate-800">
              <td>{date(a.acquired_at)}</td><td>{a.sensor}{a.platform ? ` (${a.platform})` : ""}</td><td>{pct(a.valid_fraction)}</td><td>{pct(a.clear_fraction)}</td>
              <td><button className="underline" onClick={() => setView(view === a.id ? null : a.id)}>{view === a.id ? "hide" : "view"}</button></td></tr>))}</tbody></table></div>
          : <Empty>No imagery yet.</Empty>}
      </div>
    </div>
  );
}

function AnalysePanel({ assets, analysisId, setAnalysisId, setOverlays, selected, setSelected }: {
  assets: Asset[]; analysisId: string | null; setAnalysisId: (id: string | null) => void; setOverlays: (o: Overlay[]) => void;
  selected: string | null; setSelected: (id: string | null) => void;
}) {
  const s = useScope();
  const analyses = useApi<Analysis[]>(s.areaId ? `/api/analyses?area_id=${s.areaId}` : null);
  const s2 = useMemo(() => assets.filter((a) => a.sensor === "sentinel-2").sort((a, b) => (a.acquired_at ?? "").localeCompare(b.acquired_at ?? "")), [assets]);
  const s1 = useMemo(() => assets.filter((a) => a.sensor === "sentinel-1"), [assets]);
  const [before, setBefore] = useState(""); const [after, setAfter] = useState("");
  const [sb, setSb] = useState(""); const [sa, setSa] = useState("");
  const [useWeather, setUseWeather] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const job = useJobPoll(jobId, () => analyses.reload());
  const [layer, setLayer] = useState<"none" | "probability" | "epistemic_uncertainty">("probability");
  const an = useApi<Analysis>(analysisId ? `/api/analyses/${analysisId}` : null);
  const obs = useApi<Observation[]>(analysisId ? `/api/observations?analysis_id=${analysisId}&geometry=false` : null);
  const img = useAuthImage(analysisId && layer !== "none" && an.data?.status === "succeeded" ? `/api/analyses/${analysisId}/layers/${layer}.png` : null);
  useEffect(() => {
    if (!img.url || !an.data) return setOverlays([]);
    api.get<{ coordinates: Overlay["coordinates"] }>(`/api/assets/${an.data.after_asset_id}/bounds`)
      .then((b) => setOverlays([{ id: "layer", url: img.url!, coordinates: b.coordinates, opacity: 0.75 }]));
  }, [img.url, an.data, setOverlays]);
  if (!s.areaId) return <Empty>Select or create an area first.</Empty>;

  async function run() {
    setErr(null);
    try {
      const r = await api.post<Analysis>("/api/analyses", { area_id: s.areaId, before_asset_id: before, after_asset_id: after,
        sar_before_asset_id: sb || null, sar_after_asset_id: sa || null, use_weather_context: useWeather });
      setJobId(r.job_id); setAnalysisId(r.id);
    } catch (e) { setErr((e as Error).message); }
  }
  const sel = obs.data?.find((o) => o.id === selected);
  return (
    <div className="space-y-3">
      <ErrorBox msg={err} />
      <div className="card space-y-2">
        <h3 className="font-semibold">New verification analysis</h3>
        <label className="label">Before (Sentinel-2)</label>
        <AssetSelect assets={s2} value={before} onChange={setBefore} />
        <label className="label">After (Sentinel-2)</label>
        <AssetSelect assets={s2} value={after} onChange={setAfter} />
        <details className="text-sm"><summary className="cursor-pointer">Optional independent SAR pair (Sentinel-1)</summary>
          <div className="mt-2 space-y-2"><AssetSelect assets={s1} value={sb} onChange={setSb} /><AssetSelect assets={s1} value={sa} onChange={setSa} />
            <p className="text-xs muted">Counts as corroboration only when same orbit geometry and the SAR interval covers the optical interval.</p></div></details>
        <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={useWeather} onChange={(e) => setUseWeather(e.target.checked)} /> Weather context (NASA POWER)</label>
        <button className="btn-primary" disabled={!can(s.role, "analyse") || !before || !after || before === after} onClick={run}>Run analysis</button>
        <JobStatus job={job} />
      </div>
      <div className="card">
        <h3 className="mb-1 font-semibold">Analyses</h3>
        {analyses.data?.length ? <ul className="space-y-1 text-sm">{analyses.data.map((a) => (
          <li key={a.id}><button onClick={() => setAnalysisId(a.id)} className={`w-full rounded px-2 py-1 text-left hover:bg-slate-100 dark:hover:bg-slate-800 ${a.id === analysisId ? "bg-slate-100 dark:bg-slate-800" : ""}`}>
            {date(a.created_at)} · <span className={a.status === "failed" ? "text-rose-600" : ""}>{a.status}</span>
            {a.summary?.n_objects != null && <span className="muted"> · {a.summary.n_objects} objects</span>}</button></li>))}</ul>
          : <Empty>No analyses yet.</Empty>}
      </div>
      {an.data && (
        <div className="card space-y-2">
          <div className="flex items-center justify-between"><h3 className="font-semibold">Result</h3>
            <select className="input !w-44" value={layer} onChange={(e) => setLayer(e.target.value as typeof layer)}>
              <option value="probability">Change probability</option><option value="epistemic_uncertainty">Epistemic uncertainty</option><option value="none">No raster layer</option>
            </select></div>
          {an.data.status === "failed" && <ErrorBox msg="Analysis failed - see the job error above or in the dashboard." />}
          {an.data.summary?.registration && <p className="text-xs muted">Co-registration: {an.data.summary.registration.applied ? "applied" : "not applied"},
            residual {num(an.data.summary.registration.residual_px)} px. Detection threshold {num(an.data.summary.detection_threshold)}.</p>}
          <div className="max-h-80 overflow-y-auto">
            <table className="w-full text-xs"><thead className="text-left muted"><tr><th>Ref</th><th>Category</th><th>Area</th><th>Conf.</th><th>Evid.</th><th>Assessment</th></tr></thead>
              <tbody>{(obs.data ?? []).map((o) => (
                <tr key={o.id} onClick={() => setSelected(o.id)} className={`cursor-pointer border-t border-slate-100 dark:border-slate-800 ${o.id === selected ? "bg-brand-50 dark:bg-brand-700/20" : ""}`}>
                  <td className="font-mono">{o.ref}</td><td className="capitalize">{cat(o.category)}</td><td>{fmtArea(o.area_m2)}</td>
                  <td>{num(o.model_confidence)}</td><td><LevelBadge l={o.evidence_level} /></td><td><AssessmentBadge a={o.system_assessment} /></td></tr>))}</tbody></table>
          </div>
          {sel && <div className="rounded-lg border border-slate-200 p-2 text-sm dark:border-slate-800">
            <div className="font-mono text-xs">{sel.ref}</div>
            <ul className="mt-1 list-disc pl-4 text-xs">{sel.assessment_reasons.map((r, i) => <li key={i}>{r}</li>)}</ul>
            <Link className="mt-1 inline-block text-xs underline" to={`/verify?obs=${sel.id}`}>Open in verification centre →</Link></div>}
        </div>
      )}
    </div>
  );
}

interface WaterResult {
  gap_days: number; comparability: "near_coincident" | "not_comparable";
  summary_km2: Record<string, number | null>; notes: string[]; measured_reliability: string;
  method: Record<string, string>;
}
// Same colours as the PNG the API renders (reference blue slot 1, sequential blue 250, orange slot 2).
const WATER_LEGEND: [string, string, string][] = [
  ["corroborated_water", "#257de0", "Water - both sensors agree"],
  ["sar_only_water", "#84b9f3", "Water - SAR only (optical clouded)"],
  ["optical_only_water", "#84b9f3", "Water - optical only (no SAR)"],
  ["disputed_optical_water", "#f47230", "Disputed - optical water, SAR dry"],
  ["disputed_sar_water", "#f47230", "Disputed - SAR water, optical dry"],
];

/** Flood / surface-water extent from one optical and one SAR acquisition. Disagreements are shown, not resolved. */
function WaterPanel({ assets, setOverlays }: { assets: Asset[]; setOverlays: (o: Overlay[]) => void }) {
  const s = useScope();
  const opt = useMemo(() => assets.filter((a) => a.sensor === "sentinel-2" || a.sensor === "landsat"), [assets]);
  const sar = useMemo(() => assets.filter((a) => a.sensor === "sentinel-1"), [assets]);
  const [o, setO] = useState(""); const [r, setR] = useState("");
  const [res, setRes] = useState<WaterResult | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  // Default to the optical/SAR pair closest in time (corroboration needs <= 3 days); the user can change either.
  useEffect(() => {
    if (o || r) return;
    const t = (a: Asset) => (a.acquired_at ? Date.parse(a.acquired_at) : NaN);
    let best: [number, string, string] | null = null;
    for (const a of opt) for (const b of sar) {
      const gap = Math.abs(t(a) - t(b));
      if (Number.isFinite(gap) && (!best || gap < best[0])) best = [gap, a.id, b.id];
    }
    if (best) { setO(best[1]); setR(best[2]); }
  }, [opt, sar, o, r]);
  const q = o && r ? `/api/areas/${s.areaId}/water-extent?optical_asset_id=${o}&sar_asset_id=${r}` : null;
  const img = useAuthImage(res && q ? `${q}&format=png` : null);
  useEffect(() => {
    if (!img.url || !o) return setOverlays([]);
    api.get<{ coordinates: Overlay["coordinates"] }>(`/api/assets/${o}/bounds`)
      .then((b) => setOverlays([{ id: "water", url: img.url!, coordinates: b.coordinates, opacity: 0.9 }]));
  }, [img.url, o, setOverlays]);
  if (!s.areaId) return <Empty>Select or create an area first.</Empty>;

  async function run() {
    if (!q) return;
    setErr(null); setBusy(true); setRes(null);
    try { setRes(await api.get<WaterResult>(q)); } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  }
  const sm = res?.summary_km2;
  return (
    <div className="space-y-3">
      <ErrorBox msg={err} />
      <div className="card space-y-2">
        <h3 className="font-semibold">Surface-water extent</h3>
        <p className="text-xs muted">Maps water separately from an optical and a SAR acquisition. Only pixels where both
          sensors agree are called corroborated; disagreements stay visible.</p>
        <label className="label">Optical (Sentinel-2 / Landsat)</label>
        <AssetSelect assets={opt} value={o} onChange={setO} />
        <label className="label">SAR (Sentinel-1)</label>
        <AssetSelect assets={sar} value={r} onChange={setR} />
        <button className="btn-primary" disabled={!q || busy} onClick={run}>{busy ? <Spinner /> : "Map water"}</button>
      </div>
      {res && sm && (
        <div className="card space-y-2 text-sm">
          <p>Acquisitions {num(res.gap_days, 1)} days apart ·{" "}
            <b>{res.comparability === "near_coincident" ? "near-coincident" : "not comparable for corroboration"}</b></p>
          {res.notes.map((n, i) => <p key={i} className="rounded bg-amber-50 p-2 text-xs dark:bg-amber-900/30">{n}</p>)}
          <table className="w-full text-xs"><tbody>
            {WATER_LEGEND.map(([k, c, label]) => (
              <tr key={k} className="border-t border-slate-100 dark:border-slate-800">
                <td className="py-1"><span className="mr-2 inline-block h-3 w-4 rounded-sm align-middle" style={{ background: c }} />{label}</td>
                <td className="text-right tabular-nums">{num(sm[k] as number, 3)} km²</td></tr>))}
            <tr className="border-t border-slate-200 font-semibold dark:border-slate-700"><td className="py-1">Water claimed</td>
              <td className="text-right tabular-nums">{num(sm.water_claimed_km2 as number, 3)} km²</td></tr>
            <tr><td>Share independently corroborated</td><td className="text-right tabular-nums">{pct(sm.water_corroborated_share as number | null)}</td></tr>
          </tbody></table>
          <p className="text-xs muted">Measured reliability: {res.measured_reliability}</p>
          <details className="text-xs"><summary className="cursor-pointer">Method</summary>
            <ul className="mt-1 list-disc pl-4">{Object.entries(res.method).map(([k, v]) => <li key={k}><b>{k}</b>: {v}</li>)}</ul></details>
        </div>
      )}
    </div>
  );
}

function AssetSelect({ assets, value, onChange }: { assets: Asset[]; value: string; onChange: (v: string) => void }) {
  return (
    <select className="input" value={value} onChange={(e) => onChange(e.target.value)}>
      <option value="">- choose -</option>
      {assets.map((a) => <option key={a.id} value={a.id}>{date(a.acquired_at)} · {a.platform ?? a.provider} · clear {pct(a.clear_fraction)}</option>)}
    </select>
  );
}
