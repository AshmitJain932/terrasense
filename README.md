# TerraMind Verify

TerraMind Verify checks satellite-detected changes for civilian infrastructure and disaster monitoring. It runs
open Sentinel-1 and Sentinel-2 data through a change detector and then an evidence engine. For every change, it
reports separately:

- **how sure the model is** (calibrated probability);
- **how good the evidence is** (cloud, coregistration, sensor and temporal coverage);
- **whether the change has been verified** (system assessment plus human review).

When the evidence does not support a conclusion, it says **"Insufficient evidence for a reliable conclusion."**
rather than guessing.

> **Naming:** "TerraMind" is also the name of an IBM/ESA Earth-observation foundation model (April 2025). This
> project is unrelated and does not use it. See `docs/DECISIONS.md` D12.

## What is in the box

| Engine | What it does | Code |
|---|---|---|
| A. Temporal Earth Memory | Per-area archive of S2 acquisitions; seasonal harmonic baselines; k-of-n persistence check on later acquisitions | `ai/temporal.py`, `pipeline/ingest.py` |
| B. Multi-sensor fusion | S1 SAR evidence with geometry/interval comparability checks; S1/S2 water fusion that preserves disagreement; quality indicators per sensor | `ai/sar.py`, `ai/water.py`, `ai/evidence.py` |
| C. Trust & verification | Calibrated ensemble (FC-Siam-diff ×5, Platt), object verifier, alternative-explanation checks (cloud, shadow, misregistration, phenology, illumination, sensor), abstaining policy, human review workflow | `ai/inference.py`, `ai/verifier.py`, `ai/evidence.py` |
| D. Grounded assistant | Answers only from org-scoped database tools; every cited observation is checked; optional Claude mode with the same check | `services/assistant.py` |

**Product:**
- FastAPI backend with RBAC (viewer/analyst/reviewer/admin) and organisation isolation;
- a PostGIS job queue and worker;
- a React + MapLibre UI: dashboard, analysis workspace, temporal explorer, verification centre, assistant,
  reports, models;
- PDF reports with provenance;
- a hash-chained audit log.

## Quick start (development)

You need Python 3.12+, Node 22+, and PostgreSQL 16 with PostGIS 3.4.

Create a virtual environment and install the backend:

```bash
python -m venv .venv && . .venv/bin/activate
```

```bash
pip install -e "backend[dev]"
```

Copy the example settings. In development, every value is optional.

```bash
cp .env.example .env
```

Create the database, then apply migrations:

```bash
createdb terramind && psql terramind -c "CREATE EXTENSION postgis"
```

```bash
cd backend && alembic upgrade head && cd ..
```

Start the API, the worker and the UI, each in its own terminal:

```bash
uvicorn terramind.api.main:app --reload --port 8000
```

```bash
python -m terramind.worker
```

```bash
cd frontend && npm ci && npm run dev
```

The UI runs at http://localhost:5173 and proxies `/api` to port 8000.

### Model weights

The trained weights are **not committed**. OSCD, the dataset they are trained on, is licensed for non-commercial
research, and weights derived from it may carry those terms. The model cards, with hashes, training logs and
validation metrics, are in `models/*/card.json`. The object verifier's 14 logistic-regression coefficients
(`models/s2_object_verifier/verifier.json`) are committed so the benchmark tables can be checked; they are also
derived from OSCD, so the same terms apply to them. To reproduce the weights on CPU (about 1.5 h on 4 cores):

```bash
python research/experiments/prepare_oscd.py --src data_cache/oscd/data --dst data_cache/oscd/npz
```

```bash
python research/experiments/train_change_models.py --arch fc_siam_diff --seeds 0 1 2 3 4 --iters 2500 --out models/s2_fc_siam_diff_ens
```

```bash
python research/experiments/run_benchmarks.py
```

`run_benchmarks.py` also fits the object verifier and the policy thresholds on the validation cities and writes
`models/s2_object_verifier/`. Without weights, the API and UI still run, but analyses fail with a clear
"model missing" error. The app does not substitute fake results.

### Demo mode (open data, no paid credentials)

```bash
python -m terramind.demo
```

The demo:
- creates a demo organisation with four users, one per role;
- creates the project "Navi Mumbai airport works";
- finds the clearest Sentinel-2 scenes from 2019 and 2024 (Earth Search);
- builds about 80 scenes of temporal memory;
- finds a Sentinel-1 RTC pair with matching geometry (Planetary Computer);
- runs the verification and writes the PDF report.

**What to expect.** On the current scenes (2019-03-29 → 2024-02-06), the verification finds 54 change objects and
abstains on **all 54** ("Insufficient evidence for a reliable conclusion."). Five years of airport construction
weaken the phase-correlation peak (response 0.046, against a reliability cut-off of 0.05), so the alignment of the
two dates cannot be confirmed. The sun elevation also differs by 16°. Evidence quality is 0.59, just under the
"medium" level needed for a conclusion. Each object's reasons name both factors. We left this as it is rather than
tune a threshold to make the demo look better; the objects stay in the review queue. The Water tab opens on the
closest-in-time S1/S2 pair (0.2 days apart). There, 0.38 km² of water is corroborated by both sensors and about
1 km² is shown as disputed. The two acquisitions are about 5 hours apart over tidal creeks, a plausible but
unverified cause of the disagreement.

The demo password is printed once; set `TERRAMIND_DEMO_PASSWORD` to choose your own. If a provider is
unreachable, the demo stops and says which data is missing. It never fabricates imagery.

### Docker

```bash
POSTGRES_PASSWORD=$(python -c "import secrets;print(secrets.token_urlsafe(24))") TERRAMIND_SECRET_KEY=$(python -c "import secrets;print(secrets.token_urlsafe(48))") docker compose up --build
```

The Docker files were written but **not built or run in the development sandbox**, which had no Docker daemon.
Treat them as untested until CI builds them.

## Tests

```bash
pytest -q
```

```bash
cd frontend && npm run typecheck && npm test
```

The suites cover:
- geospatial: raster validation, reprojection, grids, coregistration, masks;
- ML: models, sliding window, normalisation, calibration and metrics;
- integration: auth and RBAC, uploads, end-to-end analysis, review, reports, assistant, audit tamper detection,
  cross-tenant isolation;
- security: headers, rate limits, SSRF, SQL injection, secrets.

The end-to-end tests use a transparent spectral-difference test double instead of the trained network, so they
run without weights. The double is declared as such in the test code.

## Research and results

| Document | Content |
|---|---|
| `docs/COMPETITIVE_ANALYSIS.md`, `RESEARCH_GAP_ANALYSIS.md`, `PRODUCT_DIFFERENTIATION.md`, `TECHNICAL_FEASIBILITY.md` | Phase 0 research |
| `research/benchmark_report.md`, `research/benchmark_results.csv`, `research/error_analysis.md` | Experiments 1, 4, 5 and 6 on OSCD: classical baseline vs FC-EF vs BIT-lite vs ensemble vs TerraMind Verify, clean and degraded |
| `research/exp2_temporal_persistence.md` | Experiment 2: persistence checks on real S2 time series (semi-synthetic perturbations) |
| `research/exp3_cross_sensor.md` | Experiment 3: S1 vs S2 water corroboration on Sen1Floods11 (test + Bolivia OOD) |
| `research/cloud_mask_eval.json` | Heuristic cloud mask vs Sen2Cor SCL on 18 real scenes |
| `docs/SECURITY.md`, `docs/DECISIONS.md` | Security controls and scan results; design decisions |

### Headline numbers, with caveats

- **Experiment 3:**
  - Pixels where both sensors agree on water were labelled water 98.3% of the time on the test split and 95.9%
    on Bolivia.
  - Water claims from SAR alone were right only 58–62% of the time.
  - The abstaining policy makes a claim on about 91–92% of pixels.
- **OSCD, 10 test cities, same detector with and without verification** (`research/benchmark_report.md`):
  - object precision 0.415 → **0.628**;
  - false-positive objects 1.62 → **0.58 per km²**;
  - ground-truth objects found 41.4% → 36.1%.

  Under synthetic clouds, precision is 0.275 → 0.586 and false positives 2.26 → 0.40 per km², but recall halves.
- **Absolute detection is weak:** pixel F1 is 0.26 (ensemble) and 0.30 (verified), well below published OSCD
  results. We do not claim state-of-the-art detection.
- **What did not work** (all in the benchmark report):
  - Platt calibration made test calibration worse;
  - the object verifier inverts under synthetic cloud;
  - policy thresholds could not be learned from 3 validation cities;
  - the detector fails on one bright arid test city.

## Limitations (read before use)

- **Sensor and resolution:** Sentinel-2 at 10 m cannot see objects much smaller than about 30 m. Change
  categories describe spectral behaviour, not land use, ownership or intent.
- **Training data:** the detector was trained on OSCD, which has 24 cities, L1C, and no acquisition dates. The
  platform runs on L2A, so the radiometric domain shifts. Performance outside urban change is not established.
- **Cloud masking:** uploads without a provider mask fall back to a heuristic mask with limited recall (about 0.2–0.7
  against SCL on cloudy scenes; thin cloud and haze are largely missed).
- **SAR corroboration** applies only to built-up and water changes, and only with a comparable S1 pair.
- **Assessments are advisory:** they are not decisions. Human review is a separate, audited step.
- **Out of scope:** the system is not built for, and must not be used for, targeting, weapons guidance,
  identifying individuals, or automated decisions that harm people.

## Data and attribution

- Copernicus Sentinel data (ESA), via Element 84 Earth Search and Microsoft Planetary Computer.
- Landsat (USGS).
- NASA POWER.
- Basemap: Sentinel-2 cloudless 2016 by EOX IT Services GmbH (CC BY 4.0).
- Research datasets:
  - OSCD (Daudt et al., 2018);
  - Sen1Floods11 (Bonafilia et al., 2020; CC BY 4.0).
