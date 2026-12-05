import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { api } from "./api";
import type { Area, Me, Project } from "./types";

interface Scope {
  me: Me | null;
  role: string | null;
  projects: Project[];
  areas: Area[];
  projectId: string | null;
  areaId: string | null;
  area: Area | null;
  setProjectId: (id: string | null) => void;
  setAreaId: (id: string | null) => void;
  reloadProjects: () => void;
  reloadAreas: () => void;
}

const Ctx = createContext<Scope | null>(null);
export const useScope = () => {
  const c = useContext(Ctx);
  if (!c) throw new Error("ScopeProvider missing");
  return c;
};

export function ScopeProvider({ children }: { children: ReactNode }) {
  const [me, setMe] = useState<Me | null>(null);
  const [projects, setProjects] = useState<Project[]>([]);
  const [areas, setAreas] = useState<Area[]>([]);
  const [projectId, setP] = useState<string | null>(sessionStorage.getItem("tm_project"));
  const [areaId, setA] = useState<string | null>(sessionStorage.getItem("tm_area"));
  const [pt, setPt] = useState(0);
  const [at, setAt] = useState(0);

  useEffect(() => {
    api.get<Me>("/api/auth/me").then(setMe).catch(() => undefined);
  }, []);
  useEffect(() => {
    api.get<Project[]>("/api/projects").then((ps) => {
      setProjects(ps);
      if (ps.length && !ps.some((p) => p.id === projectId)) setProjectId(ps[0].id);
    }).catch(() => undefined);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pt]);
  useEffect(() => {
    if (!projectId) return setAreas([]);
    api.get<Area[]>(`/api/projects/${projectId}/areas`).then((as) => {
      setAreas(as);
      if (!as.some((a) => a.id === areaId)) setAreaId(as[0]?.id ?? null);
    }).catch(() => setAreas([]));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, at]);

  const setProjectId = (id: string | null) => {
    setP(id);
    if (id) sessionStorage.setItem("tm_project", id);
    else sessionStorage.removeItem("tm_project");
  };
  const setAreaId = (id: string | null) => {
    setA(id);
    if (id) sessionStorage.setItem("tm_area", id);
    else sessionStorage.removeItem("tm_area");
  };
  const org = sessionStorage.getItem("tm_org");
  const role = me?.memberships.find((m) => m.org_id === org)?.role ?? me?.memberships[0]?.role ?? null;
  return (
    <Ctx.Provider value={{
      me, role, projects, areas, projectId, areaId, area: areas.find((a) => a.id === areaId) ?? null,
      setProjectId, setAreaId, reloadProjects: () => setPt((x) => x + 1), reloadAreas: () => setAt((x) => x + 1),
    }}>
      {children}
    </Ctx.Provider>
  );
}

export const can = (role: string | null, cap: "read" | "review" | "analyse" | "admin") => {
  const caps: Record<string, string[]> = {
    admin: ["read", "review", "analyse", "admin"], analyst: ["read", "review", "analyse"],
    reviewer: ["read", "review"], viewer: ["read"],
  };
  return !!role && (caps[role] ?? []).includes(cap);
};
