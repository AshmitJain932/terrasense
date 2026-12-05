import { useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { Empty, ErrorBox } from "../components/ui";
import { date, num, pct } from "../lib/format";
import { useApi, useAuthImage } from "../lib/hooks";
import { useScope } from "../lib/scope";
import type { TimelinePoint } from "../lib/types";

const INDICES = [["NDVI", "vegetation"], ["NDBI", "built-up / bare"], ["MNDWI", "open water"], ["BRIGHT", "visible brightness"]] as const;

interface Ev { id: string; observation_id: string | null; event_type: string; status: string; first_seen: string; last_checked: string | null; details: Record<string, any> }

export default function Temporal() {
  const s = useScope();
  const tl = useApi<TimelinePoint[]>(s.areaId ? `/api/areas/${s.areaId}/timeline` : null);
  const ev = useApi<Ev[]>(s.areaId ? `/api/areas/${s.areaId}/events` : null);
  const [index, setIndex] = useState<(typeof INDICES)[number][0]>("NDVI");
  const [onlyUsable, setOnlyUsable] = useState(true);
  const [pick, setPick] = useState<string | null>(null);
  const ql = useAuthImage(pick ? `/api/assets/${pick}/quicklook.png` : null);
  const s2 = useMemo(() => (tl.data ?? []).filter((p) => p.sensor !== "sentinel-1"), [tl.data]);
  const series = useMemo(() => s2.filter((p) => !onlyUsable || p.usable).map((p) => ({
    t: Date.parse(p.date), date: date(p.date), value: p.stats[`${index}_p50`] ?? null, clear: p.clear_fraction, asset: p.asset_id, platform: p.platform,
  })).filter((p) => p.value !== null), [s2, index, onlyUsable]);
  const allObs = useMemo(() => s2.map((p) => ({ t: Date.parse(p.date), clear: p.clear_fraction, usable: p.usable ? 1 : 0, date: date(p.date) })), [s2]);
  if (!s.areaId) return <div className="p-4"><Empty>Select an area to open its Temporal Earth Memory.</Empty></div>;
  const tick = (t: number) => new Date(t).toISOString().slice(0, 7);
  return (
    <div className="space-y-3 p-4">
      <div className="flex flex-wrap items-center gap-3">
        <h1 className="text-xl font-semibold">Temporal Earth Memory · {s.area?.name}</h1>
        <span className="text-sm muted">{s2.length} optical acquisitions · {s2.filter((p) => p.usable).length} usable · {(tl.data ?? []).length - s2.length} SAR</span>
      </div>
      <ErrorBox msg={tl.error} />
      {!s2.length ? <Empty>No acquisitions yet. In the Workspace → Imagery, use “Build temporal memory”.</Empty> : (
        <>
          <div className="card">
            <div className="mb-2 flex flex-wrap items-center gap-2">
              <h2 className="font-semibold">Area median {index}</h2><span className="text-xs muted">({INDICES.find((i) => i[0] === index)?.[1]}; clear pixels only)</span>
              <select className="input !w-32" value={index} onChange={(e) => setIndex(e.target.value as typeof index)}>{INDICES.map(([k]) => <option key={k}>{k}</option>)}</select>
              <label className="flex items-center gap-1 text-sm"><input type="checkbox" checked={onlyUsable} onChange={(e) => setOnlyUsable(e.target.checked)} /> usable acquisitions only</label>
              <span className="ml-auto text-xs muted">click a point to view the scene</span>
            </div>
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={series} margin={{ left: 0, right: 12, top: 8 }} onClick={(e) => {
                const p = (e as { activePayload?: { payload: { asset: string } }[] })?.activePayload?.[0]?.payload; if (p) setPick(p.asset); }}>
                <CartesianGrid stroke="currentColor" strokeOpacity={0.08} vertical={false} />
                <XAxis dataKey="t" type="number" scale="time" domain={["dataMin", "dataMax"]} tickFormatter={tick} fontSize={11} stroke="currentColor" strokeOpacity={0.5} />
                <YAxis fontSize={11} width={44} stroke="currentColor" strokeOpacity={0.5} domain={["auto", "auto"]} />
                <Tooltip labelFormatter={(t) => new Date(Number(t)).toISOString().slice(0, 10)}
                  formatter={(v, _n, item) => [`${num(Number(v), 3)} (clear ${pct((item.payload as { clear: number }).clear)})`, index]}
                  contentStyle={{ fontSize: 12 }} />
                <Line dataKey="value" stroke="#257de0" strokeWidth={2} dot={{ r: 4, fill: "#257de0", strokeWidth: 2, stroke: "var(--color-white, #fff)" }} activeDot={{ r: 6, fill: "#257de0" }} connectNulls isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="card">
            <h2 className="mb-1 font-semibold">Observation quality over time</h2>
            <p className="mb-2 text-xs muted">Clear-sky fraction of the area per acquisition. Filled = usable (≥ 30% clear), hollow = excluded from the baseline.</p>
            <ResponsiveContainer width="100%" height={150}>
              <ScatterChart margin={{ left: 0, right: 12, top: 8 }}>
                <CartesianGrid stroke="currentColor" strokeOpacity={0.08} vertical={false} />
                <XAxis dataKey="t" type="number" scale="time" domain={["dataMin", "dataMax"]} tickFormatter={tick} fontSize={11} stroke="currentColor" strokeOpacity={0.5} />
                <YAxis dataKey="clear" domain={[0, 1]} tickFormatter={(v) => pct(v)} fontSize={11} width={44} stroke="currentColor" strokeOpacity={0.5} />
                <ZAxis range={[60, 60]} />
                <Tooltip formatter={(v, n) => [n === "clear" ? pct(Number(v)) : String(v), n === "clear" ? "clear" : String(n)]} labelFormatter={() => ""} contentStyle={{ fontSize: 12 }} />
                <Scatter data={allObs.filter((p) => p.usable)} fill="#257de0" isAnimationActive={false} />
                <Scatter data={allObs.filter((p) => !p.usable)} fill="none" stroke="#257de0" strokeWidth={1.5} isAnimationActive={false} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <div className="grid gap-3 lg:grid-cols-2">
            <div className="card">
              <h2 className="mb-1 font-semibold">Scene {pick ? date(s2.find((p) => p.asset_id === pick)?.date) : ""}</h2>
              {ql.url ? <img src={ql.url} alt="true-colour quicklook of the selected acquisition" className="max-h-96 rounded" /> : <Empty>Select a point on the chart.</Empty>}
            </div>
            <div className="card">
              <h2 className="mb-1 font-semibold">Temporal events</h2>
              <p className="mb-2 text-xs muted">Change events tracked through later acquisitions: persistent, transient, undetermined, or not diagnostic (the change is within this location's seasonal variability, so later acquisitions cannot confirm or refute it).</p>
              {ev.data?.length ? <table className="w-full text-xs"><thead className="muted text-left"><tr><th>First seen</th><th>Type</th><th>Status</th><th>Last checked</th></tr></thead>
                <tbody>{ev.data.map((e) => <tr key={e.id} className="border-t border-slate-100 dark:border-slate-800"><td>{date(e.first_seen)}</td>
                  <td className="capitalize">{e.event_type.replaceAll("_", " ")}</td><td className="capitalize">{e.status.replaceAll("_", " ")}</td><td>{date(e.last_checked)}</td></tr>)}</tbody></table>
                : <Empty>No events yet - run an analysis.</Empty>}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
