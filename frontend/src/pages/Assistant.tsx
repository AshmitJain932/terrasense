import { useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { ErrorBox, Spinner } from "../components/ui";
import { api } from "../lib/api";
import { useScope } from "../lib/scope";

interface Answer { answer: string; mode: "deterministic" | "llm"; model?: string; citations: { id: string; ref: string }[];
  tool_calls: { tool: string; args: Record<string, unknown> }[]; warnings: string[] }
interface Turn { q: string; a?: Answer; err?: string }

const EXAMPLES = ["Which detected changes require manual verification?", "Summarise what changed in this project",
  "Show low confidence changes", "Where did the system abstain?", "What imagery is available?", "Show persistent changes",
  "Compare 2024-01-01 and 2024-06-30"];

export default function Assistant() {
  const s = useScope();
  const [q, setQ] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);
  const [scope, setScope] = useState<"project" | "area" | "org">("project");
  async function ask(e?: FormEvent, text?: string) {
    e?.preventDefault();
    const question = (text ?? q).trim();
    if (question.length < 2) return;
    setBusy(true); setQ("");
    setTurns((t) => [...t, { q: question }]);
    try {
      const a = await api.post<Answer>("/api/assistant/ask", { question,
        project_id: scope === "project" ? s.projectId : null, area_id: scope === "area" ? s.areaId : null });
      setTurns((t) => t.map((x, i) => (i === t.length - 1 ? { ...x, a } : x)));
    } catch (er) {
      setTurns((t) => t.map((x, i) => (i === t.length - 1 ? { ...x, err: (er as Error).message } : x)));
    } finally { setBusy(false); }
  }
  return (
    <div className="mx-auto flex h-full max-w-4xl flex-col p-4">
      <h1 className="text-xl font-semibold">Analysis assistant</h1>
      <p className="text-sm muted">Answers only from stored observations, imagery and analyses. Every observation it mentions is cited and links to its evidence; it does not see imagery it has not been given and will say so.</p>
      <div className="mt-3 flex-1 space-y-4 overflow-y-auto">
        {!turns.length && <div className="flex flex-wrap gap-2">{EXAMPLES.map((x) => <button key={x} className="btn-ghost text-left" onClick={() => ask(undefined, x)}>{x}</button>)}</div>}
        {turns.map((t, i) => (
          <div key={i} className="space-y-2">
            <div className="ml-auto w-fit max-w-[80%] rounded-xl bg-brand-600 px-3 py-2 text-sm text-white">{t.q}</div>
            {t.err && <ErrorBox msg={t.err} />}
            {!t.a && !t.err && <Spinner />}
            {t.a && (
              <div className="card text-sm">
                <AnswerText text={t.a.answer} cites={t.a.citations} />
                <div className="mt-2 flex flex-wrap gap-2 border-t border-slate-100 pt-2 text-xs muted dark:border-slate-800">
                  <span>mode: {t.a.mode}{t.a.model ? ` (${t.a.model})` : ""}</span>
                  <span>· tools: {t.a.tool_calls.map((c) => c.tool).join(", ") || "none"}</span>
                  <span>· {t.a.citations.length} citation(s)</span>
                </div>
                {t.a.warnings.map((w, j) => <p key={j} className="mt-1 text-xs text-amber-700 dark:text-amber-300">{w}</p>)}
              </div>
            )}
          </div>
        ))}
      </div>
      <form onSubmit={ask} className="mt-3 flex gap-2">
        <select className="input !w-36" value={scope} onChange={(e) => setScope(e.target.value as typeof scope)} aria-label="scope">
          <option value="project">this project</option><option value="area">this area</option><option value="org">all projects</option></select>
        <input className="input" maxLength={2000} placeholder="Ask about detected changes, evidence, imagery…" value={q} onChange={(e) => setQ(e.target.value)} />
        <button className="btn-primary" disabled={busy}>Ask</button>
      </form>
    </div>
  );
}

/** Render answer text, turning cited refs (only those the server verified) into links. */
function AnswerText({ text, cites }: { text: string; cites: { id: string; ref: string }[] }) {
  const byRef = new Map(cites.map((c) => [c.ref, c.id]));
  const parts = text.split(/(OBS-[0-9A-F]{8})/g);
  return (
    <div className="whitespace-pre-wrap leading-relaxed">
      {parts.map((p, i) => byRef.has(p)
        ? <Link key={i} to={`/verify?obs=${byRef.get(p)}`} className="font-mono text-brand-700 underline dark:text-brand-500">{p}</Link>
        : <span key={i}>{p}</span>)}
    </div>
  );
}
