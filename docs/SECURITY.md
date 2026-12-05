# TerraMind Verify — Security

This document describes the threat model, the controls that are **implemented and tested**, the scan results at the
time of writing, and known gaps. Anything listed under "Gaps" is not implemented; do not assume it is.

## 1. Scope and responsible-use boundary

TerraMind Verify verifies changes to civilian infrastructure and monitors disasters. The product deliberately
does **not** provide:

- target identification, tracking or weapons guidance;
- identification of individual people. At 10 m Sentinel-2 resolution this is physically impossible, and the
  product does not ingest higher-resolution imagery of people;
- automated decisions that act on people. Every system assessment is advisory, and human review is a separate,
  audited state.

Change categories describe spectral behaviour ("vegetation loss", "new bright surface"). They do not describe land
use, ownership or intent, and reports say so explicitly.

## 2. Threat model (summary)

| Asset | Threat | Main controls |
|---|---|---|
| Organisation data (areas, imagery, observations, reviews) | Cross-tenant access | `X-Org-Id` scoping on every query; membership re-checked from DB on each request; integration test `test_other_org_cannot_see_or_review` |
| Accounts | Credential stuffing / brute force | argon2id hashes, per-account lockout (5 failures → 15 min, answered with 429), auth-route rate limit (20/min/IP) |
| API | Abuse / DoS | per-IP sliding-window limiter (240/min), upload size cap (512 MB), raster pixel cap (144 Mpx), AOI area cap, job queue instead of in-request processing |
| Server | Malicious uploads (polyglots, decompression bombs, GDAL driver abuse) | magic-byte check (TIFF/BigTIFF only), GDAL opened with `GDAL_DISABLE_READDIR_ON_OPEN`, allowed-extension list, dtype allow-list, dimension check before reading pixels, content-addressed storage outside the web root, random file names |
| Server | SSRF via scene references | `validate_scene_ref`: https only, exact host allow-list (3 public open-data buckets), no ports/userinfo, collection must match; the client never supplies arbitrary URLs |
| Server / users | Instruction injection via metadata | TIFF tags are sanitised (`sanitise_tags`: control chars stripped, length/count capped), stored as inert data, never interpreted, evaluated or passed to a shell; test `test_embedded_metadata_is_inert` |
| Assistant | Prompt injection / fabricated evidence | tools run with the caller's org id (not chosen by the model); every `OBS-xxxxxxxx` reference in an LLM answer is checked against the tool results it received, and on any mismatch the deterministic answer is returned instead |
| Audit trail | Tampering | append-only `audit_logs` with a SHA-256 hash chain (`prev_hash` → `hash`); `/api/system/audit/verify` recomputes the chain; test edits a row and expects detection |
| Browser | XSS, clickjacking, mixed content | strict CSP (no inline script, `object-src 'none'`, `frame-ancestors 'none'`), `X-Content-Type-Options`, `Referrer-Policy`, HSTS; React escaping; token in `sessionStorage` (not `localStorage`) |
| Secrets | Leakage in repo / logs | settings only from environment / `.env` (git-ignored); production refuses to start without an explicit `TERRAMIND_SECRET_KEY` or with dev DB credentials; error handler returns generic 500s; test scans the repo for committed secrets |

## 3. Implemented controls (where to find them)

- **Authentication:** `backend/terramind/security/passwords.py` (argon2id via `argon2-cffi`) and
  `security/tokens.py` (HS256 JWT with `aud`, `iss`, `exp`, `nbf` and `jti`; claims are required). Tokens carry
  only the user id. Roles are always read again from the database, so a role change or removal takes effect
  immediately.
- **RBAC:** four roles: viewer < analyst < reviewer < admin. Reviewers record the review outcome; analysts run
  analyses and upload; viewers only read. Server-side enforcement is in `api/deps.py`. The frontend hides
  controls only for convenience.
- **Organisation isolation:** every model with tenant data has `org_id`, and every router filters on it. Resources
  from another organisation return 404, not 403, so their existence is not revealed.
- **Input validation:** Pydantic schemas with length and range bounds, and AOI polygon validation
  (`geo/grid.validate_polygon_geojson`: valid, non-self-intersecting, ≤ 2,000 vertices, area cap). SQL goes through
  SQLAlchemy only, with no string-built queries; a test checks that SQL-injection payloads are inert.
- **Secure uploads:** `api/routers/imagery.py` and `geo/raster.inspect_raster`. Files are streamed to disk with a
  size cap, the magic bytes are checked, then the file is inspected under a restricted GDAL environment. The
  SHA-256 is recorded, and a duplicate in the same area returns 409. A file that fails validation is deleted.
- **Rate limiting:** `security/ratelimit.py` is an in-process limiter (see Gaps).
- **Audit log:** `security/audit.py`. It covers login success and failure, uploads, analysis creation, reviews,
  report generation and admin actions, with a hash chain.
- **Background jobs:** the DB queue (`FOR UPDATE SKIP LOCKED`) runs in a separate worker process. Job payloads
  are IDs, never code.
- **Container:** non-root user (uid 10001), slim base image, no build tools in the runtime stage, and a
  healthcheck. Compose requires `POSTGRES_PASSWORD` and has no default.

## 4. Scan results (2026-12-05)

| Tool | Scope | Result |
|---|---|---|
| `bandit -r backend/terramind` | static analysis, Python | 0 High, 0 Medium, 6 Low. Four are `try/except: pass/continue` (B110/B112) in best-effort paths: the optional model card for report limitations, a per-band tag read, and skipping a failed SAR scene. B404/B603/B607 come from a fixed-argument `git rev-parse HEAD` call for the provenance code version, with no user input. Accepted. |
| `pip-audit` | Python environment | Before: 5 advisories, all in `setuptools 78.1.0` (PYSEC-2025-49, PYSEC-2026-3447, GHSA-xmj3-9gf7-h52w). After upgrading, and raising the build requirement to `setuptools>=84.1`: **no known vulnerabilities**. `torch`/`torchvision` CPU wheels come from the PyTorch index and cannot be audited by pip-audit. |
| `npm audit` | frontend, all dependencies | 0 vulnerabilities |
| `npm audit --omit=dev` | frontend, production | 0 vulnerabilities |
| `tests/security/` | headers, rate limit, error leakage, SQLi, SSRF scene refs, production settings, committed secrets | passing |

Re-run with:

```bash
bandit -q -r backend/terramind
```

```bash
pip-audit
```

```bash
cd frontend && npm audit
```

```bash
pytest tests/security -q
```

## 5. Gaps (not implemented — do not assume)

- **The rate limiter is per-process.** With several API replicas, put a shared limiter at the reverse proxy or in
  Redis.
- **No token revocation list.** Access tokens live 60 minutes and there are no refresh tokens. Logout is
  client-side. Disabling a user takes effect immediately because membership is re-checked on every request, but
  a stolen token stays valid for its user until it expires.
- **No MFA or SSO.** These are expected for enterprise deployments and not built.
- **No antivirus scanning of uploads.** Uploads are restricted to TIFF and parsed only by GDAL. A GDAL parser
  vulnerability remains a risk: keep GDAL/rasterio patched and run the worker in a sandbox (seccomp,
  read-only rootfs) in production.
- **Encryption at rest** depends on the deployment (database and volume encryption). The application does not
  encrypt stored imagery.
- **CSRF:** the API uses bearer tokens in headers, not cookies, so classic CSRF does not apply. If cookie auth is
  added later, add CSRF tokens.
- **Docker images were not built or scanned in the development sandbox** (no Docker daemon). Run
  `docker build` and an image scanner (e.g. Trivy) in CI.

## 6. Reporting

Report suspected vulnerabilities privately to the maintainers, not in public issues.
