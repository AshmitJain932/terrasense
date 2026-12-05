# Technical Feasibility

## 1. Build environment constraints (measured)

| Resource | Available | Consequence |
|---|---|---|
| CPU | 4 cores, no GPU | Models must train in minutes to hours on CPU. Small Siamese CNNs: yes. ViT-L GFMs: no. |
| RAM | 15 GB | OSCD (~0.5 GB uint16) fits in memory |
| Docker | Client only, no daemon in the build sandbox | Compose files are written but **cannot be executed here**. Native PostgreSQL 16 + PostGIS 3 is used for development and tests. |
| Network | Open via proxy | STAC search and COG reads verified (see §2) |

## 2. Data sources: verified reachable on 2026-12-05, no credentials

| Source | Endpoint | Collections used | Licence / terms |
|---|---|---|---|
| Element84 Earth Search | `earth-search.aws.element84.com/v1` | `sentinel-2-l2a` (COG + SCL), `sentinel-2-l1c`, `cop-dem-glo-30` | Copernicus Sentinel data: free, full and open; attribution required |
| Microsoft Planetary Computer | `planetarycomputer.microsoft.com/api/stac/v1` (anonymous SAS token) | `sentinel-1-rtc`, `sentinel-1-grd`, `landsat-c2-l2` | Per-collection licence; Landsat is public domain |
| Copernicus Data Space Ecosystem | `catalogue.dataspace.copernicus.eu/stac` | Search without credentials; downloads need a free account (adapter is credential-gated) | Copernicus licence |
| NASA POWER | `power.larc.nasa.gov/api/temporal/daily/point` | Daily precipitation and temperature (context evidence) | Public |
| Open-Meteo archive | `archive-api.open-meteo.com` | Alternative weather. **Returned HTTP 429 (daily limit) from the shared build IP**, so it is not the default. | Free for non-commercial use |

Earth Search's `sentinel-1-grd` and `landsat-c2-l2` point to *requester-pays* AWS buckets. We use Planetary
Computer for those instead.

## 3. Training and evaluation datasets

| Dataset | Use | Access verified | Licence note |
|---|---|---|---|
| **OSCD** (13-band S2, 14 train / 10 test cities) | Experiments 1, 4, 5 | HF mirror `blanchon/OSCD_MSI` (parquet, ~380 MB) downloaded | Original licence is research use. The mirror says "unknown". **Not for commercial model weights without clearance.** |
| **Sen1Floods11** hand-labelled (446 S1+S2 chips; official Bolivia hold-out) | Experiments 3, 4, 5 | Public GCS bucket `gs://sen1floods11` listed over HTTPS | CC BY 4.0 |
| Real S2 L2A time series (Earth Search) | Experiment 2 (persistence) and the demo | COG window reads | Copernicus licence |

## 4. Model feasibility

| Model | Params (approx.) | CPU training on OSCD | Verdict |
|---|---|---|---|
| Image differencing / CVA + Otsu | 0 | n/a | Baseline 1 |
| FC-Siam-diff (Daudt 2018) | ~1.35 M | ~10–30 min | Baseline 2 (open-source reference architecture) |
| BIT-style (CNN + transformer tokens), reduced | ~1–3 M | ~30–60 min | Baseline 3 ("second competitive research model") |
| ChangeFormer full / GFM (Prithvi-600M, TerraMind-L) | 40 M–600 M+ | Infeasible on CPU | Deferred. Kept as an interface plus a documented experiment plan. |
| Deep ensemble of 3–5 FC-Siam-diff seeds | 5× | ~1–2 h | The TerraMind epistemic-uncertainty component |

## 5. Risk register

| Risk | Likelihood | Mitigation |
|---|---|---|
| OSCD is tiny (14 training cities), so metrics are noisy | High | Report per-city results and bootstrap CIs over cities, never a single number |
| L1C (OSCD) vs. L2A (production) domain shift | High | Per-image robust standardisation; flagged as a known limitation; L1C ingest offered |
| Semi-synthetic perturbations (clouds, shifts) over-simplify reality | Medium | Label them as synthetic in every table; add real-cloud evaluation via Sen1Floods11 S2 chips |
| Earth Search or Planetary Computer API changes | Medium | Provider adapter interface; previously ingested data keeps working offline |
| No Docker daemon in the build sandbox | Certain | Compose is written and statically checked; the native stack is tested |
| Name collision with IBM/ESA TerraMind | Certain | Flagged in COMPETITIVE_ANALYSIS §0 |
