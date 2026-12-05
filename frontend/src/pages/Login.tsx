import { useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { api, auth } from "../lib/api";
import { ErrorBox } from "../components/ui";

export default function Login() {
  const nav = useNavigate();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [org, setOrg] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErr(null);
    try {
      const r = await api.post<{ access_token: string }>(mode === "login" ? "/api/auth/login" : "/api/auth/register",
        mode === "login" ? { email, password } : { email, password, organisation_name: org });
      auth.token = r.access_token;
      const me = await api.get<{ memberships: { org_id: string }[] }>("/api/auth/me");
      auth.org = me.memberships[0]?.org_id ?? null;
      nav("/");
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex h-full items-center justify-center bg-gradient-to-br from-slate-900 via-slate-900 to-teal-950 p-4">
      <form onSubmit={submit} className="card w-full max-w-sm space-y-3">
        <div className="flex items-center gap-2">
          <img src="/favicon.svg" className="h-8 w-8" alt="" />
          <div>
            <h1 className="text-lg font-bold">TerraMind Verify</h1>
            <p className="text-xs muted">Detect, verify and explain change on Earth - with evidence.</p>
          </div>
        </div>
        <div className="flex gap-1 rounded-lg bg-slate-100 p-1 text-sm dark:bg-slate-800">
          {(["login", "register"] as const).map((m) => (
            <button type="button" key={m} onClick={() => setMode(m)}
              className={`flex-1 rounded-md py-1 ${mode === m ? "bg-white shadow dark:bg-slate-900" : ""}`}>
              {m === "login" ? "Sign in" : "Create organisation"}
            </button>
          ))}
        </div>
        <div><label className="label" htmlFor="email">Email</label>
          <input id="email" className="input" type="email" autoComplete="username" required value={email} onChange={(e) => setEmail(e.target.value)} /></div>
        <div><label className="label" htmlFor="pw">Password</label>
          <input id="pw" className="input" type="password" autoComplete={mode === "login" ? "current-password" : "new-password"} required
            value={password} onChange={(e) => setPassword(e.target.value)} />
          {mode === "register" && <p className="mt-1 text-xs muted">≥ 12 characters, 3 of: lower, upper, digit, symbol.</p>}</div>
        {mode === "register" && <div><label className="label" htmlFor="org">Organisation</label>
          <input id="org" className="input" required minLength={2} value={org} onChange={(e) => setOrg(e.target.value)} /></div>}
        <ErrorBox msg={err} />
        <button className="btn-primary w-full justify-center" disabled={busy}>{mode === "login" ? "Sign in" : "Create"}</button>
      </form>
    </div>
  );
}
