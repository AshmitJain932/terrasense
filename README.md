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
| C. Trust & verification | Change detector (Siamese ResNet-18 ×3, SSL4EO-pretrained encoder, Platt), object verifier (sign-constrained, cloud-aware), alternative-explanation checks (cloud, shadow, misregistration, phenology, illumination, sensor), abstaining policy, human review workflow | `ai/inference.py`, `ai/verifier.py`, `ai/evidence.py` |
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
validation metrics, are in `models/*/card.json`. The object verifier's 4 logistic-regression coefficients
(`models/s2_object_verifier/verifier.json`) are committed so the benchmark tables can be checked; they are also
derived from OSCD, so the same terms apply to them.

The detector's encoder starts from the **SSL4EO-S12** self-supervised ResNet-18 weights for 13-band Sentinel-2
(Wang et al., 2022; CC-BY-4.0; [torchgeo/resnet18_sentinel2_all_moco](https://huggingface.co/torchgeo/resnet18_sentinel2_all_moco)).
Download them once into `data_cache/pretrained/`; the training script records their SHA-256 in the model card.

The product detector is `s2_siam_resnet18_ssl4eo_cv14` (`docs/DECISIONS.md` D19): 3 members trained on all 14 OSCD
training cities, plus 5 fold ensembles used only to fit calibration, threshold, verifier and policy. The easiest way
to reproduce it is the cross-validation Colab notebook below (about 30 minutes of training on a GPU). Unzip its
weights zip in the repository root; the matching verifier is already committed. On CPU, the steps below train the earlier 3-city detector (about 1.5 h on 4 cores); the
cross-validated one needs 6 times as much training (see the notebook for the exact commands).

```bash
python research/experiments/prepare_oscd.py --src data_cache/oscd/data --dst data_cache/oscd/npz
```

```bash
mkdir -p data_cache/pretrained && curl -L -o data_cache/pretrained/resnet18_sentinel2_all_moco.pth https://huggingface.co/torchgeo/resnet18_sentinel2_all_moco/resolve/main/resnet18_sentinel2_all_moco-59bfdff9.pth
```

```bash
python research/experiments/train_change_models.py --arch siam_resnet18 --seeds 0 1 2 --iters 2500 --lr 1e-3 --pretrained data_cache/pretrained/resnet18_sentinel2_all_moco.pth --out models/s2_siam_resnet18_ssl4eo_ens
```

The previous detector (`--arch fc_siam_diff --seeds 0 1 2 3 4 --out models/s2_fc_siam_diff_ens`) and the
no-pretraining control (`--arch siam_resnet18 --seeds 0 --out models/s2_siam_resnet18_scratch`) are trained the
same way; the benchmark uses them as comparison methods.

```bash
python research/experiments/run_benchmarks.py
```

**On a GPU (Google Colab):** `notebooks/colab_train_detector.ipynb` does all of the above in one run. It retrains the
comparison models and trains a larger candidate (Siamese ResNet-50, SSL4EO-pretrained, ×5), with optional extra
training data. It then re-runs the benchmark, where validation picks the detector, and offers the results and
weights as downloads. Both scripts use CUDA automatically when it is available (`--device`, mixed precision via
`--amp`). No token is needed to open either notebook:

- [Train and compare detectors](https://colab.research.google.com/github/AshmitJain932/terrasense/blob/main/notebooks/colab_train_detector.ipynb)
  (`colab_train_detector.ipynb`).
- [Cross-validated fitting on all 14 training cities](https://colab.research.google.com/github/AshmitJain932/terrasense/blob/main/notebooks/colab_cross_validation.ipynb)
  (`colab_cross_validation.ipynb`, `docs/DECISIONS.md` D19). It trains 5 fold models and a final detector, fits
  calibration, threshold, verifier and policy on out-of-fold predictions instead of 3 validation cities, and tests
  once.
- [More training data from Google Earth Engine](https://colab.research.google.com/github/AshmitJain932/terrasense/blob/main/notebooks/colab_earth_engine_extra_data.ipynb)
  (`colab_earth_engine_extra_data.ipynb`, D21). It exports about 50 areas of Sentinel-2 L1C imagery with
  "new building" labels from Open Buildings Temporal, then trains the detector without and with them and benchmarks
  both. Needs an Earth Engine Cloud project (the free noncommercial tier is enough).

`run_benchmarks.py` also selects the detector (best validation pixel F1), fits the object verifier, the policy
thresholds and the candidate pool on the validation cities, and writes `models/s2_object_verifier/`.

Without weights, the API and UI still run, but analyses fail with a clear "model missing" error. The app does not substitute fake results.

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

CI (`.github/workflows/ci.yml`) builds the image on every push, starts it with PostGIS, checks `/api/health`
and loads the change models. Its first run found two real problems, now fixed: the image could not start (a
missing system library for rasterio), and two dependencies had known advisories. The compose file has not been
used for a production deployment.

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
| `research/benchmark_report.md`, `research/benchmark_results.csv`, `research/error_analysis.md` | Experiments 1, 4, 5, 6 and 7 on OSCD: classical baseline vs FC-EF vs BIT-lite vs ensemble vs TerraMind Verify, clean and degraded; GPU re-run in `research/runs/colab_r50/` |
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
- **OSCD, 10 test cities** (`research/benchmark_report.md`):
  - Current product (cross-validated on all 14 training cities, D19, Experiment 8): the detector reaches pixel F1
    **0.508** [0.345, 0.657] and finds 62% of ground-truth objects. The previous release had 0.330 and 38%.
  - TerraMind Verify finds **50.2%** of ground-truth objects with **object precision 0.741** and **0.37
    false-positive objects per km²**. The previous release found 33.8%, at 0.839 and 0.17 per km². The new
    product finds more and is somewhat less precise.
  - Under synthetic clouds, Verify keeps precision at 0.621 (detector alone: 0.329), at the cost of recall.
- **Detection is still well short of perfect:** half of the real changes are missed, and the 95% interval is
  wide (10 test cities). We do not claim state-of-the-art detection.
- **What did not work, or only partly** (all in the benchmark report):
  - on clean imagery, Verify's gain over its own detector comes almost entirely from abstaining on one
    misregistered city;
  - the redesigned verifier no longer inverts under cloud (AUC 0.79), but it is poorly calibrated on clean imagery
    and changes no decision, because policy thresholds still cannot be learned from 3 validation cities;
  - adding classical CVA candidates for missed cities lowered precision overall and was not adopted;
  - a larger ResNet-50 detector, trained on a Colab GPU, lost to the ResNet-18 one on validation and test. The same
    GPU run reproduced Verify's results closely, but single-model scores varied by up to 0.19 between runs;
  - the current verification policy sends every unclaimed classical (CVA) candidate to the review queue:
    3838 objects on clean test imagery, 12.5 per km²;
  - 49 extra training areas exported from Earth Engine (Open Buildings Temporal labels) lowered validation and test
    F1 (test 0.304 → 0.212) and were not adopted (D21);
  - Platt calibration again worsened pixel ECE;
  - one bright, arid test city is still largely missed (F1 0.14).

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
- Pretrained encoder: SSL4EO-S12 (Wang et al., 2022; CC-BY-4.0), via torchgeo.
- Research datasets:
  - OSCD (Daudt et al., 2018);
  - Sen1Floods11 (Bonafilia et al., 2020; CC BY 4.0).
