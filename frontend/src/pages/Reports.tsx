import { useState } from "react";
import { Empty, ErrorBox, JobStatus } from "../components/ui";
import { api } from "../lib/api";
import { date } from "../lib/format";
import { useApi, useJobPoll } from "../lib/hooks";
import { can, useScope } from "../lib/scope";
import type { Analysis, Job } from "../lib/types";

interface Rep { id: string; title: string; analysis_id: string | null; sha256: string; created_at: string }

export default function Reports() {
  const s = useScope();
  const reps = useApi<Rep[]>(`/api/reports${s.projectId ? `?project_id=${s.projectId}` : ""}`);
  const ans = useApi<Analysis[]>(s.projectId ? `/api/analyses?project_id=${s.projectId}` : null);
  const [aid, setAid] = useState(""); const [title, setTitle] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const job = useJobPoll(jobId, reps.reload);
  async function create() {
    setErr(null);
    try { setJobId((await api.post<Job>("/api/reports", { analysis_id: aid, title: title || null })).id); }
    catch (e) { setErr((e as Error).message); }
  }
  async function download(r: Rep) {
    try {
      const url = await api.blobUrl(`/api/reports/${r.id}/download`);
      const a = document.createElement("a"); a.href = url; a.download = `terramind-report-${r.id.slice(0, 8)}.pdf`; a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    } catch (e) { setErr((e as Error).message); }
  }
  return (
    <div className="space-y-3 p-4">
      <h1 className="text-xl font-semibold">Reports</h1>
      <ErrorBox msg={err} />
      <div className="card flex flex-wrap items-end gap-2">
        <div className="min-w-64 flex-1"><label className="label">Analysis</label>
          <select className="input" value={aid} onChange={(e) => setAid(e.target.value)}><option value="">- choose a finished analysis -</option>
            {(ans.data ?? []).filter((a) => a.status === "succeeded").map((a) => <option key={a.id} value={a.id}>{date(a.created_at)} · {a.summary?.n_objects ?? 0} objects · {a.id.slice(0, 8)}</option>)}</select></div>
        <div className="min-w-64 flex-1"><label className="label">Title (optional)</label><input className="input" maxLength={300} value={title} onChange={(e) => setTitle(e.target.value)} /></div>
        <button className="btn-primary" disabled={!aid || !can(s.role, "analyse")} onClick={create}>Generate PDF</button>
        <JobStatus job={job} />
      </div>
      <div className="card">
        {reps.data?.length ? <table className="w-full text-sm"><thead className="text-left text-xs muted"><tr><th>Created</th><th>Title</th><th>SHA-256</th><th /></tr></thead>
          <tbody>{reps.data.map((r) => <tr key={r.id} className="border-t border-slate-100 dark:border-slate-800"><td>{r.created_at.slice(0, 16).replace("T", " ")}</td>
            <td>{r.title}</td><td className="font-mono text-xs">{r.sha256.slice(0, 16)}…</td>
            <td><button className="btn-ghost" onClick={() => download(r)}>Download</button></td></tr>)}</tbody></table>
          : <Empty>No reports yet.</Empty>}
        <p className="mt-2 text-xs muted">Each PDF lists data sources, model versions, evidence, limitations and provenance hashes; its integrity is checked on every download.</p>
      </div>
    </div>
  );
}
