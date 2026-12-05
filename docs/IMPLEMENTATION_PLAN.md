# Implementation Plan and Roadmap

## Repository audit (Phase 0)

The working directory was **empty**: no existing code, no git history. There is no existing functionality to
preserve. The build environment is described in TECHNICAL_FEASIBILITY.md §1.

## Architecture (adapted from the brief §5)

```
terramind/
├── backend/terramind/          # one installable Python package (API + AI share code)
│   ├── api/                    # FastAPI routers, dependencies, app factory
│   ├── db/                     # SQLAlchemy/GeoAlchemy2 models, session; migrations in backend/migrations
│   ├── security/               # passwords, JWT, RBAC, rate limiting, upload validation, audit chain
│   ├── geo/                    # raster IO + validation, reprojection, co-registration, indices, quality, polygonise, render
│   ├── providers/              # STAC adapters (Earth Search, Planetary Computer, CDSE), NASA POWER, local upload
│   ├── ai/                     # models (FC-Siam-diff, FC-EF, BIT-lite), CVA, uncertainty, calibration,
│   │                           # object verifier, temporal memory, SAR/optical fusion, metrics
│   ├── pipeline/               # TerraMind Verify orchestrator, ingestion, temporal memory builder
│   ├── services/               # assistant, reports (PDF), provenance
│   └── worker.py               # DB-backed job worker (SELECT … FOR UPDATE SKIP LOCKED)
├── frontend/                   # React + TypeScript + Vite + MapLibre + Tailwind + Recharts
├── infrastructure/docker/      # Dockerfiles; docker-compose.yml at repo root
├── models/                     # trained weights + model cards (small CNNs only)
├── research/                   # experiments/, benchmarks/, benchmark_results.csv, reports
├── tests/                      # unit/ integration/ geospatial/ ml/ performance/ security/
└── docs/
```

Why a single Python package instead of separate `backend/` and `ai/` trees: inference in the API must use
*exactly* the code that was benchmarked. Splitting the two invites drift. Module boundaries are kept with
sub-packages.

## Key decisions (ADR summary; full list in docs/DECISIONS.md)

1. **PostGIS from day one.** No SQLite fallback. Spatial queries are part of the product, so tests run against a
   real PostGIS.
2. **No Redis/Celery.** Jobs are rows in PostgreSQL, claimed with `SKIP LOCKED`. That leaves one fewer moving
   part. Redis is only needed for multi-instance rate limiting, which is documented.
3. **Rasters stay out of the database.** GeoTIFFs live in an object-store abstraction (local filesystem
   implemented). The database stores metadata, footprints and hashes.
4. **Start with small supervised Siamese CNNs**, selected by controlled experiment. GFMs are deferred
   (PANGAEA evidence plus CPU-only constraint).
5. **Three-axis output contract** (model confidence / evidence quality / verification status), enforced in the
   database schema, the API and the UI.

## Phases and exit criteria

| Phase | Scope | Exit criterion (tested) |
|---|---|---|
| 0 | Research docs, audit, plan | Four docs + this plan |
| 1 | FastAPI, PostGIS schema + Alembic, JWT auth, RBAC, orgs/projects/areas, secure upload, raster metadata | API tests green against PostGIS |
| 2 | Provider adapters, AOI-window ingestion, reprojection to common grid, co-registration, cloud masks, quicklooks | Geospatial tests (CRS, resolution, corrupt files, empty AOI) green; real S2 ingest works |
| 3 | Trained change models (CVA, FC-EF, FC-Siam-diff, BIT-lite), inference, polygons, evaluation tools | `benchmark_results.csv` rows from held-out OSCD test cities |
| 4 | Quality assessment, alternative explanations, temporal evidence, ensemble uncertainty, calibration, verifier, abstention, human review | Experiments 1, 2, 4, 6; review workflow tests |
| 5 | SAR (S1 RTC) ingest + change, optical/SAR agreement with independence rules | Experiment 3 on Sen1Floods11 |
| 6 | Grounded assistant (deterministic planner; optional Claude with citation verification), PDF reports | Tests prove that no uncited claim is emitted |
| 7 | Rate limits, audit hash-chain, security scans (bandit, pip-audit, npm audit), Dockerfiles/compose, docs | Security checks recorded in docs/SECURITY.md |
