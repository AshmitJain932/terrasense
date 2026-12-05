// Thin typed client for the TerraMind Verify API. The token lives in sessionStorage (cleared with the tab).
export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

const TOKEN_KEY = "tm_token";
const ORG_KEY = "tm_org";

export const auth = {
  get token() {
    return sessionStorage.getItem(TOKEN_KEY);
  },
  set token(t: string | null) {
    if (t) sessionStorage.setItem(TOKEN_KEY, t);
    else sessionStorage.removeItem(TOKEN_KEY);
  },
  get org() {
    return sessionStorage.getItem(ORG_KEY);
  },
  set org(o: string | null) {
    if (o) sessionStorage.setItem(ORG_KEY, o);
    else sessionStorage.removeItem(ORG_KEY);
  },
};

function headers(extra: Record<string, string> = {}): Record<string, string> {
  const h: Record<string, string> = { ...extra };
  if (auth.token) h.Authorization = `Bearer ${auth.token}`;
  if (auth.org) h["X-Org-Id"] = auth.org;
  return h;
}

async function handle(r: Response) {
  if (r.status === 401) {
    auth.token = null;
    if (!location.pathname.startsWith("/login")) location.assign("/login");
  }
  if (!r.ok) {
    let msg = r.statusText;
    try {
      const j = await r.json();
      msg = typeof j.detail === "string" ? j.detail
        : Array.isArray(j.detail) ? j.detail.map((d: { loc?: string[]; msg?: string }) =>
          `${(d.loc ?? []).filter((x) => x !== "body").join(".")}: ${d.msg ?? "invalid"}`).join("; ")
        : JSON.stringify(j.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(r.status, msg);
  }
  if (r.status === 204) return null;
  return r.headers.get("content-type")?.includes("application/json") ? r.json() : r.blob();
}

export const api = {
  get: <T,>(path: string): Promise<T> => fetch(path, { headers: headers() }).then(handle),
  post: <T,>(path: string, body?: unknown): Promise<T> =>
    fetch(path, {
      method: "POST",
      headers: headers({ "Content-Type": "application/json" }),
      body: body === undefined ? undefined : JSON.stringify(body),
    }).then(handle),
  del: (path: string) => fetch(path, { method: "DELETE", headers: headers() }).then(handle),
  form: <T,>(path: string, fd: FormData): Promise<T> =>
    fetch(path, { method: "POST", headers: headers(), body: fd }).then(handle),
  blobUrl: async (path: string): Promise<string> => {
    const b = (await fetch(path, { headers: headers() }).then(handle)) as Blob;
    return URL.createObjectURL(b);
  },
};

export function qs(params: Record<string, string | number | boolean | undefined | null>) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null && v !== "") p.set(k, String(v));
  const s = p.toString();
  return s ? `?${s}` : "";
}
