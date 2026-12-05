import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, api, auth, qs } from "../lib/api";

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

afterEach(() => { vi.unstubAllGlobals(); sessionStorage.clear(); });

describe("api client", () => {
  it("sends the bearer token and organisation header", async () => {
    auth.token = "tok"; auth.org = "org-1";
    const f = vi.fn().mockResolvedValue(json(200, { ok: true }));
    vi.stubGlobal("fetch", f);
    await api.get("/api/x");
    expect(f.mock.calls[0][1].headers).toMatchObject({ Authorization: "Bearer tok", "X-Org-Id": "org-1" });
  });
  it("turns FastAPI 422 detail arrays into readable messages", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json(422, {
      detail: [{ loc: ["body", "email"], msg: "too short" }, { loc: ["body", "password"], msg: "required" }],
    })));
    await expect(api.post("/api/auth/login", {})).rejects.toThrow("email: too short; password: required");
  });
  it("keeps the status code and server message on errors", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json(409, { detail: "duplicate asset" })));
    const e = (await api.get("/api/y").catch((x: unknown) => x)) as ApiError;
    expect(e).toBeInstanceOf(ApiError);
    expect(e.status).toBe(409);
    expect(e.message).toBe("duplicate asset");
  });
  it("builds query strings without empty values", () => {
    expect(qs({ a: 1, b: "", c: null, d: undefined, e: false })).toBe("?a=1&e=false");
    expect(qs({})).toBe("");
  });
});
