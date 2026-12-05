# Experiment 2: does temporal persistence separate lasting change from transient anomalies?

**Script:** `research/experiments/exp2_temporal_persistence.py`
**Results:** `research/exp2_temporal_persistence.json`, plus the per-row data in `research/exp2_temporal_rows.csv`
(8,400 rows).
**Code under test:** `backend/terramind/ai/temporal.py` (`object_temporal_evidence`), the same function the
verification pipeline calls.

## Design: real time series, synthetic perturbations (stated plainly)

**Real data:**
- Sentinel-2 L2A time series (Earth Search, 2022–2024) over 7 sites of about 2.2 km × 2.2 km;
- 79–260 acquisitions per site; Bavaria has the fewest because of cloud and snow;
- clouds, haze, SCL errors, gaps and phenology are all real;
- each object value is the mean NDVI over clear pixels of a random 6×6-pixel object, computed exactly like the
  pipeline does.

**Synthetic perturbation:** a known NDVI offset (0.10, 0.20 or 0.30, random sign) is added to the object's series.
- **persistent:** from the after-date onwards;
- **transient1:** on the after-date only;
- **transient2:** on the after-date and the next clear acquisition;
- **none:** the series is left untouched.

No imagery is fabricated; only index values are perturbed.

**Sample:** 120 objects per site, each with a random after-date in 2023 and its own before-date (the previous clear
acquisition).

**Verifiers compared:**
- **next_obs:** a common heuristic. The change is called persistent if the next clear observation still differs
  from the pre-change median by at least half the original difference.
- **static_kofn:** 3-of-5 later observations anomalous at |z| ≥ 3 against a static baseline (median and robust
  standard deviation).
- **terramind:** 3-of-5 against a harmonic seasonal baseline, plus the `not_diagnostic` rule described below.

## A product bug this experiment found, and the fix

**The bug.** In the first run (after fixing the reflectance-offset bug, `DECISIONS.md` D13), TerraMind labelled
**lasting changes "transient" in 46% of cases** at δ = 0.30, and in **90–96% of cases on cropland**. On cropland,
the seasonal NDVI swing is larger than the change, so later observations never look anomalous, whether or not the
change persisted. "Transient" then turns into a **"contradicted"** system assessment. So the product would have
rejected real changes on farmland on the basis of evidence that cannot tell either way.

**The fix** (`ai/temporal.py`). If the after-date value is itself inside the seasonal envelope (|z| < 3), the status
is `not_diagnostic`, which neither corroborates nor contradicts. It carries the reason "within the seasonal
variability of this location". Unit tests cover both the rule and the policy behaviour (`tests/unit/test_temporal.py`).
The numbers below are **after** the fix, and after a second data fix (next section).

## Second data fix: wrongly flagged scenes (D15)

The demo later exposed Earth Search items flagged `boa_offset_applied: false` whose data was already harmonised
(`DECISIONS.md` D15). The S2 reader now checks the data. The cache was re-fetched: **26 of 1,119 scenes** (2.3%) were
corrected: Punjab 11, Iowa 8, Arizona 5, Nairobi 1 and Bangladesh 1; none at Mumbai or Bavaria. One more Punjab
scene than in the earlier run failed to download (163 instead of 164).
Compared with the run before this fix, at δ = 0.30:
- persistent recall rose from 0.494 to 0.536;
- `not_diagnostic` fell from 46% to 41%;
- wrong "transient" rose from 4.6% to 5.8%.

Cropland changed most (Punjab persistent 0.042 → 0.183). Badly scaled winter scenes had been widening its
seasonal baseline. The pre-fix results are not kept in the repository.

## Results: all 7 sites pooled (840 objects per row)

Share of objects given each status:

| Scenario | next_obs: persistent | static_kofn: persistent | TerraMind: persistent | TerraMind: transient | TerraMind: not_diagnostic |
|---|---|---|---|---|---|
| none (untouched) | 0.680 | 0.055 | **0.017** | 0.018 | 0.966 |
| persistent δ=0.10 | 0.839 | 0.274 | 0.188 | 0.045 | 0.767 |
| persistent δ=0.20 | 0.893 | 0.424 | 0.399 | 0.057 | 0.544 |
| persistent δ=0.30 | 0.926 | 0.554 | 0.536 | **0.058** | 0.406 |
| transient1 δ=0.30 | 0.163 | 0.051 | **0.015** | 0.566 | 0.419 |
| transient2 δ=0.30 | **0.926** | 0.063 | **0.019** | 0.558 | 0.423 |

- **next_obs is not a usable check.** It calls 93% of two-acquisition events and 68% of untouched series
  "persistent".
- **TerraMind almost never confirms what did not persist.** 1.5–1.9% of transients and 1.7% of untouched series are
  called persistent.
- **TerraMind rarely contradicts what did persist.** 5.8% of lasting changes are called transient (46% before the
  fix).
- **The cost is coverage.** At δ = 0.30, about 41% of objects get `not_diagnostic`. The temporal engine abstains;
  the policy then decides on the other evidence.
- **static_kofn has no not_diagnostic rule**, so it labels 45% of lasting changes as transient. The comparison with
  TerraMind is therefore not like-for-like. The harmonic baseline on its own did not clearly beat the static one
  (persistent recall 0.536 vs 0.554 at δ = 0.30). The value comes from the abstention rule, not the seasonal model.

## Results by site (TerraMind, δ = 0.30)

| Site | Lasting change → persistent | → transient (wrong) | → not_diagnostic | transient1 → transient | transient1 → persistent (wrong) | untouched → persistent |
|---|---|---|---|---|---|---|
| Arizona (−112.90, 33.00; land cover not verified) | **0.967** | 0.017 | 0.017 | 0.983 | 0 | 0 |
| Mumbai (dense urban) | **0.950** | 0 | 0.050 | 0.950 | 0 | 0 |
| Bavaria (forest) | **0.842** | 0.050 | 0.108 | 0.908 | 0 | 0 |
| Nairobi (savanna) | 0.392 | 0.108 | 0.500 | 0.358 | **0.108** | **0.117** |
| Bangladesh (rice) | 0.208 | 0.083 | 0.708 | 0.250 | 0 | 0 |
| Iowa (cropland) | 0.208 | 0.075 | 0.717 | 0.250 | 0 | 0 |
| Punjab (cropland) | 0.183 | 0.075 | **0.742** | 0.258 | 0 | 0 |

**Urban, forest and the Arizona site.** The persistence check works well: lasting changes are confirmed
84–97% of the time and one-off anomalies are recognised 91–98% of the time.

**Croplands and rice.** NDVI is dominated by the crop calendar, and the engine mostly says it cannot tell
(71–74% not_diagnostic). That is the honest answer for an NDVI-based check. A harmonic model with one cycle per year
cannot represent double cropping (rice, Punjab wheat-rice).

**Savanna is the failure case.** 11–12% of transients and untouched series are called persistent. Rain-driven
greening varies from year to year and does not follow a fixed seasonal curve. Note that the "untouched" rate may also
include real land-cover change we cannot rule out.

## Limitations

1. **The perturbations are synthetic offsets** on real series. Real changes alter the spectral shape, not only NDVI,
   and real transients (smoke, flood) have their own temporal shapes.
2. **Only NDVI was tested.** The pipeline picks NDVI, NDBI or MNDWI per object (whichever changed most). Built-up
   change is usually NDBI-dominated, which is less seasonal than NDVI, so these results are probably pessimistic for
   construction.
3. **Threshold and k-of-n are fixed** (|z| ≥ 3, 3 of 5) and were not tuned. The sites were chosen for diversity, not
   sampled at random.
4. **Two-harmonic or multi-year (phenology-aware) baselines are an obvious next step** for croplands.
