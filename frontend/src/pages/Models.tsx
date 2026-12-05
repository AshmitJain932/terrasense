import { Empty, ErrorBox } from "../components/ui";
import { num } from "../lib/format";
import { useApi } from "../lib/hooks";

interface M { change_model: Record<string, any> | null; verifier: { features: string[]; meta: Record<string, any> } | null;
  registered_versions: { name: string; version_id: string; kind: string; created_at: string }[] }

export default function Models() {
  const { data, error } = useApi<M>("/api/models");
  const cm = data?.change_model; const tm = cm?.test_metrics;
  return (
    <div className="space-y-3 p-4">
      <h1 className="text-xl font-semibold">Model health</h1>
      <ErrorBox msg={error} />
      {data && !cm && <Empty>No change model deployed. Train one with research/experiments/train_change_models.py.</Empty>}
      {cm && (
        <div className="grid gap-3 lg:grid-cols-2">
          <div className="card text-sm">
            <h2 className="mb-1 font-semibold">Change model · {cm.name}</h2>
            <p>{cm.arch} deep ensemble · {cm.members} members · {cm.params_per_member?.toLocaleString()} parameters each · bands {cm.bands?.join(", ")}</p>
            <p className="mt-1">Calibration: Platt T={num(cm.temperature, 3)}, b={num(cm.bias, 3)} (fit on validation cities)</p>
            <h3 className="mt-3 font-semibold">Limitations</h3>
            <ul className="list-disc pl-5">{(cm.limitations ?? []).map((l: string) => <li key={l}>{l}</li>)}</ul>
          </div>
          <div className="card text-sm">
            <h2 className="mb-1 font-semibold">Held-out test metrics (OSCD, 10 cities)</h2>
            {tm ? <table className="w-full text-xs"><thead className="muted text-left"><tr><th>Method</th><th>Pixel F1 [95% CI]</th><th>Object precision</th><th>FP objects / km²</th><th>GT object recall</th></tr></thead>
              <tbody>{Object.entries(tm).filter(([k]) => k.startsWith("terramind")).map(([k, v]: [string, any]) => (
                <tr key={k}><td>{k}</td><td>{num(v.pixel_f1, 3)} [{num(v.pixel_f1_ci95?.[0], 3)}, {num(v.pixel_f1_ci95?.[1], 3)}]</td>
                  <td>{num(v.object_precision, 3)}</td><td>{num(v.fp_objects_per_km2, 2)}</td><td>{num(v.gt_object_recall, 3)}</td></tr>))}</tbody></table>
              : <p className="muted">Benchmarks not run yet.</p>}
            <p className="mt-2 text-xs muted">Full comparison with baselines and failure analysis: research/benchmark_report.md.</p>
          </div>
          {data.verifier && <div className="card text-sm">
            <h2 className="mb-1 font-semibold">Object verifier</h2>
            <p>Logistic regression over {data.verifier.features.length} features, fit on {data.verifier.meta.n_objects} validation objects ({data.verifier.meta.n_true} true).</p>
            <p>Detection threshold {num(data.verifier.meta.detection_threshold, 3)} · τ supported {num(data.verifier.meta.policy?.tau_supported, 3)} · τ reject {num(data.verifier.meta.policy?.tau_reject, 3)}</p>
            <p className="text-xs muted">{data.verifier.meta.selection}</p>
          </div>}
          <div className="card text-sm">
            <h2 className="mb-1 font-semibold">Versions used in analyses</h2>
            {data.registered_versions.length ? <ul className="text-xs">{data.registered_versions.map((v) => <li key={v.version_id}>{v.name} · <span className="font-mono">{v.version_id}</span> · {v.created_at.slice(0, 10)}</li>)}</ul> : <p className="muted">None yet.</p>}
          </div>
        </div>
      )}
    </div>
  );
}
