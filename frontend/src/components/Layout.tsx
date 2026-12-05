import { Suspense, useEffect, useState } from "react";
import { NavLink, Outlet, useNavigate } from "react-router-dom";
import { auth } from "../lib/api";
import { useScope } from "../lib/scope";

const NAV = [
  ["/", "Dashboard"], ["/workspace", "Workspace"], ["/temporal", "Temporal explorer"],
  ["/verify", "Verification centre"], ["/assistant", "Assistant"], ["/reports", "Reports"], ["/models", "Model health"],
] as const;

export function useTheme() {
  const [dark, setDark] = useState(() => localStorage.getItem("tm_theme") === "dark" ||
    (!localStorage.getItem("tm_theme") && matchMedia("(prefers-color-scheme: dark)").matches));
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("tm_theme", dark ? "dark" : "light");
  }, [dark]);
  return [dark, setDark] as const;
}

export default function Layout() {
  const s = useScope();
  const nav = useNavigate();
  const [dark, setDark] = useTheme();
  return (
    <div className="flex h-full">
      <aside className="flex w-56 shrink-0 flex-col border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="flex items-center gap-2 px-4 py-4">
          <img src="/favicon.svg" alt="" className="h-7 w-7" />
          <div>
            <div className="text-sm font-bold leading-tight">TerraMind Verify</div>
            <div className="text-[10px] uppercase tracking-wider muted">evidence-first change monitoring</div>
          </div>
        </div>
        <nav className="flex flex-1 flex-col gap-0.5 px-2">
          {NAV.map(([to, label]) => (
            <NavLink key={to} to={to} end={to === "/"}
              className={({ isActive }) => `rounded-lg px-3 py-2 text-sm ${isActive
                ? "bg-brand-50 font-semibold text-brand-700 dark:bg-brand-700/20 dark:text-brand-500" : "hover:bg-slate-100 dark:hover:bg-slate-800"}`}>
              {label}
            </NavLink>
          ))}
        </nav>
        <div className="border-t border-slate-200 p-3 text-xs dark:border-slate-800">
          <div className="truncate font-medium">{s.me?.email}</div>
          <div className="muted">{s.me?.memberships[0]?.org_name} · {s.role}</div>
          <div className="mt-2 flex gap-2">
            <button className="btn-ghost !px-2 !py-1 text-xs" onClick={() => setDark(!dark)} aria-label="toggle theme">
              {dark ? "☀ Light" : "☾ Dark"}
            </button>
            <button className="btn-ghost !px-2 !py-1 text-xs" onClick={() => { auth.token = null; auth.org = null; nav("/login"); }}>
              Sign out
            </button>
          </div>
        </div>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center gap-3 border-b border-slate-200 bg-white px-4 py-2 dark:border-slate-800 dark:bg-slate-900">
          <label className="text-xs muted" htmlFor="proj">Project</label>
          <select id="proj" className="input !w-56" value={s.projectId ?? ""} onChange={(e) => s.setProjectId(e.target.value || null)}>
            {!s.projects.length && <option value="">no projects yet</option>}
            {s.projects.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          <label className="text-xs muted" htmlFor="area">Area</label>
          <select id="area" className="input !w-56" value={s.areaId ?? ""} onChange={(e) => s.setAreaId(e.target.value || null)}>
            {!s.areas.length && <option value="">no areas yet</option>}
            {s.areas.map((a) => <option key={a.id} value={a.id}>{a.name} ({a.area_km2.toFixed(1)} km²)</option>)}
          </select>
          <div className="ml-auto text-[11px] muted">Civilian infrastructure &amp; disaster monitoring · not for targeting or identifying people</div>
        </header>
        <main className="min-h-0 flex-1 overflow-auto"><Suspense fallback={<div className="p-6 text-sm muted">Loading…</div>}><Outlet /></Suspense></main>
      </div>
    </div>
  );
}
